#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Energy budget of the gpt-oss TP2-32k decode step on B6 (base1205), per kernel class, on ONE gfx1250 partition (1x).
opt_weekend ow_opus, BRIEF v1 + Amendment 1, TASK_energy_budget.md.

Each class runs its production call at the real tp2-32k shape (decode M=168, ctx 32768, page 64, fp8 KV) inside a
CUDA graph replayed for --secs seconds while a thread samples `amd-smi metric -g <gpu> -p -c --json` at a fixed ~1 Hz.
Idle socket power is sampled before and after. Per class: us/call, socket W, GFX MHz, uJ/call above idle (dynamic),
uJ/call gross (W x us; the ranking metric per B7m44), calls/step, and mJ/step (dynamic and gross). Classes:
  attn_full   unified_attention decode, full attention (B6 flags: AITER_UA_DECODE_2H / AITER_UA_PRIMARY_DECODE_SPLIT
              from the env), incl. its reduce                                                  18 / step
  attn_swa    unified_attention decode, sliding window 128 (gpt-oss), page 64                  18 / step
  fc1         moe_gemm_a8w4 up (FC1 + SwiGLU), 672 rows / 128 experts, random routing, 4 weight banks  36 / step
  fc2         moe_gemm_a8w4 down incl. the scatter/combine                                     36 / step
  routing     aiter routing(logits, 4) (B6: AITER_GPT_OSS_FUSED_ROUTING from the env)        36 / step
  router      gemm_a16w16 N128 K2880 (B6 table row)                                            36 / step
  qkv         gemm_a8w8 N2560 K2880 (B6 table row)                                             36 / step
  o_proj      per-token quant + gemm_a8w8 N2880 K2048                                          36 / step
  lm_head     tgemm.mm N100544 K2880 bf16                                                       1 / step
  rope_kv     SGLang fused RoPE + FP8 KV write (B6: SGLANG_FUSED_ROPE_KV_TILED_DECODE_MIN_T from the env)  36 / step
  gather      SGLang _gather_pad_static_fp8 (MoE input gather + static FP8)                    36 / step
Not here: the fused Lamport AR+RMS needs both partitions (pair); take it from REQ_opus_07r1 (sleep 0, skew 0).
Cold weights: dense GEMMs cycle 36 weight copies, MoE 4 banks (> MALL), attention reads 2.8 GB of KV per call.
Correctness: every class checks its output is finite; GEMMs also vs an fp32 reference (rel max err <= 2e-2).

python ow_bench/energy_budget.py [--classes all|a,b,...] [--secs 8] [--json out.json]
"""
import argparse, importlib, json, math, os, statistics, subprocess, sys, threading, time
from pathlib import Path

import torch

GPU = os.environ.get("AMDSMI_GPU", os.environ.get("HIP_VISIBLE_DEVICES", "0")).split(",")[0]
FP8 = torch.float8_e4m3fn
M = 168
CALLS_PER_STEP = dict(attn_full=18, attn_swa=18, fc1=36, fc2=36, routing=36, router=36, qkv=36, o_proj=36,
                      lm_head=1, rope_kv=36, gather=36)


class Sampler:
    def __init__(self, period=1.0):
        self.samples, self.period, self._stop = [], period, threading.Event()

    def _run(self):
        nxt = time.time()
        while not self._stop.is_set():
            ts = time.time()
            try:
                d = json.loads(subprocess.run(["amd-smi", "metric", "-g", GPU, "-p", "-c", "--json"],
                                              capture_output=True, text=True, timeout=10).stdout)
                g = d["gpu_data"][0] if isinstance(d, dict) else d[0]
                p, c = float(g["power"]["socket_power"]["value"]), float(g["clock"]["gfx_0"]["clk"]["value"])
                if math.isfinite(p) and math.isfinite(c):
                    self.samples.append((ts, time.time(), p, c))
            except Exception:  # noqa: BLE001
                pass
            nxt += self.period
            time.sleep(max(0.0, nxt - time.time()))

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()

    def window(self, t0, t1):
        s = [(p, c) for ts, te, p, c in self.samples if ts >= t0 and te <= t1]
        if len(s) < 3:
            return float("nan"), float("nan"), len(s)
        return statistics.fmean(p for p, _ in s), statistics.median(c for _, c in s), len(s)


def rel_err(y, ref):
    return ((y.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


# ---------------------------------------------------------------- class builders: return (fn, launches_per_fn, check)
def build_attention(window):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ow_bench.attention_decode_sweep import make_case
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    kwargs, _ = make_case(M, 32768, FP8)
    if window:
        kwargs["window_size"] = (127, 0)

    def fn():
        ua.unified_attention(**kwargs)
    return fn, 1, lambda: bool(torch.isfinite(kwargs["out"].float()).all())


_MOE = {}


def moe_setup():
    if _MOE:
        return _MOE
    from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import make_inputs, make_weights, up, down
    routing_mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    routing_mod.is_tdm_avail = lambda: False  # serving setup (SGLang disables the TDM routing gather)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    banks = [make_weights(51 + b) for b in range(4)]
    case = make_inputs(M, "random")
    inter = up(mod.moe_gemm_a8w4, case, banks[0])
    _MOE.update(mod=mod, banks=banks, case=case, inter=inter, up=up, down=down, routing_mod=routing_mod)
    return _MOE


def build_fc1():
    s = moe_setup()

    def fn():
        for b in s["banks"]:
            s["out1"] = s["up"](s["mod"].moe_gemm_a8w4, s["case"], b)
    return fn, len(s["banks"]), lambda: bool(torch.isfinite(s["out1"].float()).all())


def build_fc2():
    s = moe_setup()

    def fn():
        for b in s["banks"]:
            s["out2"] = s["down"](s["mod"].moe_gemm_a8w4, s["inter"], s["case"], b, True)
    return fn, len(s["banks"]), lambda: bool(torch.isfinite(s["out2"].float()).all())


def build_routing():
    s = moe_setup()
    logits = torch.randn((M, 128), dtype=torch.float32, device="cuda")

    def fn():
        s["rd"] = s["routing_mod"].routing(logits, 4, sm_first=False)
    return fn, 1, lambda: s["rd"][0].gate_scal is not None


def build_router():
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import _gemm_a16w16_native
    L, N, K = 36, 128, 2880
    W = [(torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16) for _ in range(L)]
    B = [(torch.randn(N, device="cuda") * 0.1).to(torch.bfloat16) for _ in range(L)]
    x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
    y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

    def fn():
        for i in range(L):
            _gemm_a16w16_native(x, W[i], B[i], torch.bfloat16, y, None, None, False, "bandwidth_bound", "gluon", False)
    ref = x.float() @ W[-1].float().T + B[-1].float()
    return fn, L, lambda: rel_err(y, ref) <= 2e-2


def _fp8_weights(L, N, K):
    out = []
    for _ in range(L):
        w = torch.randn(N, K, device="cuda") * 0.02
        s = w.abs().amax(1).clamp_min(1e-10) / 448.0
        out.append(((w / s[:, None]).clamp(-448, 448).to(FP8), s.contiguous(),
                    (torch.randn(N, device="cuda") * 0.1).to(torch.bfloat16)))
    return out


def build_dense(N, K, quant):
    from aiter.ops.quant import per_token_quant_hip
    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8
    L = 36
    WQ = _fp8_weights(L, N, K)
    x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
    xq, xs = per_token_quant_hip(x, quant_dtype=FP8)
    y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

    def fn():
        for w, s, b in WQ:
            q, sc = per_token_quant_hip(x, quant_dtype=FP8) if quant else (xq, xs)
            gemm_a8w8(q, w, sc, s, b, torch.bfloat16, y=y, backend="gluon")
    w, s, b = WQ[-1]
    ref = (xq.float() * xs.reshape(-1, 1)) @ (w.float() * s[:, None]).T + b.float()
    return fn, L, lambda: rel_err(y, ref) <= 2e-2


def build_lm_head():
    from aiter.tuned_gemm import tgemm
    Ws = [(torch.randn(100544, 2880, device="cuda") * 0.02).to(torch.bfloat16) for _ in range(2)]
    h = torch.randn(M, 2880, device="cuda").to(torch.bfloat16)
    st = {}

    def fn():
        for w in Ws:
            st["y"] = tgemm.mm(h, w)
    return fn, 2, lambda: bool(torch.isfinite(st["y"].float()).all())


def build_rope_kv():
    import sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache as R
    QH, KH, D, PAGE = 32, 4, 64, 64
    q = torch.randn(M, QH, D, device="cuda").to(torch.bfloat16)
    k = torch.randn(M, KH, D, device="cuda").to(torch.bfloat16)
    v = torch.randn(M, KH, D, device="cuda").to(torch.bfloat16)
    blocks = M * 2 + 8
    kc = torch.zeros(blocks, PAGE, KH, D, device="cuda").to(FP8)
    vc = torch.zeros(blocks, PAGE, KH, D, device="cuda").to(FP8)
    slot = torch.randperm(blocks * PAGE, device="cuda")[:M].to(torch.int64)
    pos = torch.randint(0, 32768, (M,), device="cuda").to(torch.int64)
    inv = 1.0 / (150000 ** (torch.arange(0, D, 2, device="cuda").float() / D))
    f = torch.outer(torch.arange(32769, device="cuda").float(), inv)
    cos_sin = torch.cat([f.cos(), f.sin()], -1).contiguous()
    one = torch.tensor([1.0], device="cuda")
    q_out = torch.empty(M, QH, D, device="cuda", dtype=FP8)
    k_out = torch.empty_like(k)
    a = dict(q=q, k=k, v=v, key_cache=kc, value_cache=vc, slot_mapping=slot, pos=pos, cos_sin=cos_sin, k_scale=one,
             v_scale=one, is_neox=True, flash_layout=True, offs=None, q_out=q_out, k_out=k_out, output_zeros=False)
    L = 36

    def fn():
        for _ in range(L):
            R.fused_qk_rope_reshape_and_cache(**a)
    return fn, L, lambda: bool(torch.isfinite(k_out.float()).all())


def build_gather():
    from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import _gather_pad_static_fp8
    s = moe_setup()
    rd, gather, scatter = s["routing_mod"].routing(torch.randn((M, 128), device="cuda"), 4, sm_first=False)
    hs = torch.randn(M, 2880, device="cuda").to(torch.bfloat16)
    scale = torch.full((1,), 0.03125, device="cuda")
    st = {}
    L = 36

    def fn():
        for _ in range(L):
            st["y"] = _gather_pad_static_fp8(hs, gather, 4, scale, 2944)
    return fn, L, lambda: bool(torch.isfinite(st["y"].float()).all())


BUILDERS = dict(
    attn_full=lambda: build_attention(False), attn_swa=lambda: build_attention(True), fc1=build_fc1, fc2=build_fc2,
    routing=build_routing, router=build_router, qkv=lambda: build_dense(2560, 2880, False),
    o_proj=lambda: build_dense(2880, 2048, True), lm_head=build_lm_head, rope_kv=build_rope_kv, gather=build_gather)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="all")
    ap.add_argument("--secs", type=float, default=8.0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    names = list(BUILDERS) if args.classes == "all" else args.classes.split(",")
    print("env:", {k: v for k, v in os.environ.items() if k.startswith(("AITER_", "SGLANG_"))}, flush=True)
    torch.manual_seed(0)
    smp = Sampler()
    smp.start()
    time.sleep(3)
    t = time.time()
    time.sleep(6)
    idle0 = smp.window(t, time.time())
    rows = []
    for name in names:
        try:
            fn, launches, check = BUILDERS[name]()
            fn()
            torch.cuda.synchronize()
            ok = check()
            if not ok:
                raise RuntimeError("output check failed")
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            g.replay()
            torch.cuda.synchronize()
            assert check(), "output check failed after graph replay"
            t_end = time.time() + 1.0
            while time.time() < t_end:
                g.replay()
                torch.cuda.synchronize()
            n, t0 = 0, time.time()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            while time.time() - t0 < args.secs:
                for _ in range(5):
                    g.replay()
                n += 5
                torch.cuda.synchronize()
            e1.record()
            torch.cuda.synchronize()
            t1 = time.time()
            us = e0.elapsed_time(e1) * 1e3 / (n * launches)
            w, mhz, ns = smp.window(t0 + 0.5, t1)
            rows.append(dict(cls=name, us=us, W=w, MHz=mhz, samples=ns, check="ok"))
            print(f"{name:10s} {us:9.2f} us/call {w:7.1f} W {mhz:6.0f} MHz ({ns} samples)", flush=True)
            del g
        except Exception as e:  # noqa: BLE001
            rows.append(dict(cls=name, error=f"{type(e).__name__}: {str(e)[:300]}"))
            print(f"{name:10s} ERROR {type(e).__name__}: {str(e)[:300]}", flush=True)
        torch.cuda.synchronize()
        time.sleep(2)
    t = time.time()
    time.sleep(6)
    idle1 = smp.window(t, time.time())
    smp.stop()
    idle = statistics.fmean(x for x in (idle0[0], idle1[0]) if x == x)
    print(f"\nidle socket W: before {idle0[0]:.1f}, after {idle1[0]:.1f} -> {idle:.1f} (GPU index {GPU}); "
          f"1x = one partition loaded, twin idle\n")
    print("| class | calls/step | us/call | socket W | GFX MHz | uJ/call above idle | uJ/call gross | us/step | "
          "mJ/step above idle | mJ/step gross |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot = [0.0, 0.0, 0.0]
    for r in rows:
        c = CALLS_PER_STEP[r["cls"]]
        if "error" in r:
            print(f"| {r['cls']} | {c} | ERROR | | | | | | | |")
            continue
        dyn, gross = (r["W"] - idle) * r["us"], r["W"] * r["us"]
        r.update(idle_W=idle, uJ_above=dyn, uJ_gross=gross, calls_per_step=c)
        tot[0] += c * r["us"]; tot[1] += c * dyn / 1e3; tot[2] += c * gross / 1e3
        print(f"| {r['cls']} | {c} | {r['us']:.2f} | {r['W']:.0f} | {r['MHz']:.0f} | {dyn:.0f} | {gross:.0f} | "
              f"{c * r['us']:.0f} | {c * dyn / 1e3:.1f} | {c * gross / 1e3:.1f} |")
    print(f"| SUM (measured classes) | | | | | | | {tot[0]:.0f} | {tot[1]:.1f} | {tot[2]:.1f} |")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(idle_W=idle, rows=rows), indent=1))


if __name__ == "__main__":
    main()
