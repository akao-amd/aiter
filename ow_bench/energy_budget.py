#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Energy budget of the gpt-oss TP2-32k decode step on B6 (base1205), per kernel class, on ONE gfx1250 partition (1x).
opt_weekend ow_opus, BRIEF v1 + Amendment 1, TASK_energy_budget.md. r1: codexB review (REVIEW_energy-budget_B6_by_codexB.md).

Scope (state it with every use): a *1x synthetic* measurement — one partition loaded, its twin idle, the socket meter
covering the card. It ranks kernel classes by energy and calibrates against 1600 W x serving ITL; it does not
attribute the two-rank serving energy (both partitions share the cap; doubling a 1x gross sum double-counts the floor).

Each class runs its production call at the real tp2-32k shape (decode M=168, ctx 32768, page 64, fp8 KV) inside a CUDA
graph that holds >= ~300 us of GPU work. The graph is replayed in chunks of CHUNK replays queued back to back (no host
sync inside a chunk); a GPU event pair brackets each chunk. Per class: GPU busy time (sum of chunk events), wall time of
the phase, duty = busy / wall (gate >= 0.90, else the row is INVALID), us/call = busy / calls, socket W and GFX MHz
(fixed 1 Hz amd-smi sampling, >= 4 complete samples inside the phase, else INVALID), uJ/call above idle and gross
(W x us). INVALID rows are printed and excluded from all totals. Raw samples, phase boundaries, chunk event times,
replay and call counts go to --json.

Classes (calls/step at tp2-32k):
  attn_full  unified_attention decode, full attention, B6 split2 (launch audited: decode_2h grid (2,168,2) + reduce S=2),
             seq_lens int64 as in serving; includes its reduce                                              18
  attn_swa   unified_attention decode, sliding window 128 (window_size (127, 0)), seq_lens int64              18
  fc1        moe_gemm_a8w4 up (FC1 + SwiGLU), 672 rows / 128 experts, random routing, 4 weight banks         36
  fc2        moe_gemm_a8w4 down incl. scatter + gamma combine, 4 banks (one bank-0 FC1 intermediate: energy only) 36
  routing    aiter routing(logits, 4) (B6: AITER_GPT_OSS_FUSED_ROUTING from the env)                         36
  router     gemm_a16w16 N128 K2880, bias (B6 table row)                                                       36
  qkv        gemm_a8w8 N2560 K2880, bias (B6 table row)                                                         36
  o_proj     per_token_quant_hip + gemm_a8w8 N2880 K2048, bias                                                 36
  lm_head    tgemm.mm N100544 K2880 bf16                                                                        1
  rope_kv    SGLang fused RoPE + FP8 KV write (B6: SGLANG_FUSED_ROPE_KV_TILED_DECODE_MIN_T from the env)        36
  gather     SGLang _gather_pad_static_fp8 (MoE input gather + static FP8)                                    36
Not measured here (state separately): the fused Lamport AR+RMS (pair-only; REQ_opus_07r1 is a *pair* workload, its
own condition), the first-layer norm and final-norm/AR (2-3 calls/step), embedding, sampling.
Output checks are SMOKE checks, run on every graph output retained after the timing phase: finite everywhere;
GEMMs (router, qkv, o_proj) also within 2e-2 of an fp32 reference for the last weight copy; routing: finite gate
scales and gather/scatter indices in [-1, 4M) (-1 = padding); RoPE: q_out, k_out and both caches finite.

python ow_bench/energy_budget.py [--classes all|a,b,...] [--secs 8] [--json out.json]
"""
import argparse, importlib, json, math, os, statistics, subprocess, sys, threading, time
from pathlib import Path

import torch

GPU = os.environ.get("AMDSMI_GPU", os.environ.get("HIP_VISIBLE_DEVICES", "0")).split(",")[0]
FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
F32 = torch.float32
M = 168
CHUNK = 20
MIN_SAMPLES = 4
MIN_DUTY = 0.90
CALLS_PER_STEP = dict(attn_full=18, attn_swa=18, fc1=36, fc2=36, routing=36, router=36, qkv=36, o_proj=36,
                      lm_head=1, rope_kv=36, gather=36)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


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
                    self.samples.append([ts, time.time(), p, c])
            except Exception:  # noqa: BLE001
                pass
            nxt += self.period
            time.sleep(max(0.0, nxt - time.time()))

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()

    def window(self, t0, t1):
        s = [(p, c) for ts, te, p, c in list(self.samples) if ts >= t0 and te <= t1]
        if len(s) < MIN_SAMPLES:
            return None, None, len(s)
        return statistics.fmean(p for p, _ in s), statistics.median(c for _, c in s), len(s)


def rel_err(y, ref):
    return ((y.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


def finite(*ts):
    return all(bool(torch.isfinite(t.float()).all()) for t in ts)


# ------------------------------------------------- class builders: return (fn, calls_per_fn, smoke_check, provenance)
def build_attention(window):
    from ow_bench import attention_decode_sweep as sweep
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    kwargs, _ = sweep.make_case(M, 32768, FP8, seq_lens_dtype=torch.int64)
    prov = {}
    if window:
        kwargs["window_size"] = (127, 0)
        reps = 36
        steer = None
    else:
        from ow_bench.attention_primary_split import assert_audit, steer as audited_steer
        reps = 1
        steer = (audited_steer, assert_audit)

    def fn():
        for _ in range(reps):
            ua.unified_attention(**kwargs)

    def check():
        return finite(kwargs["out"])

    if steer is not None:
        audited_steer, assert_audit = steer
        row = dict(name="split2", producer="default", primary_split=True)

        def fn_capture():  # first eager call + capture run inside the launch audit
            observed = {}
            with audited_steer(ua, row, observed):
                fn()
            assert_audit(observed, M, True)
            prov.update(json.loads(json.dumps(observed, default=str)))
        return fn, reps, check, prov, fn_capture, (audited_steer, ua, row)
    return fn, reps, check, prov, None, None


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
    outs = [None] * 8

    def fn():
        for i in range(8):
            outs[i] = s["up"](s["mod"].moe_gemm_a8w4, s["case"], s["banks"][i % 4])
    return fn, 8, lambda: finite(*outs), {"banks": 4, "rows": 672, "up_row_tiles_env":
                                          os.environ.get("AITER_32K_MOE_UP_ROW_TILES")}, None, None


def build_fc2():
    s = moe_setup()
    outs = [None] * 8

    def fn():
        for i in range(8):
            outs[i] = s["down"](s["mod"].moe_gemm_a8w4, s["inter"], s["case"], s["banks"][i % 4], True)
    return fn, 8, lambda: finite(*outs), {"banks": 4, "scatter_combine": True}, None, None


def build_routing():
    s = moe_setup()
    g = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn((M, 128), dtype=F32, device="cuda", generator=g)
    outs = [None] * 36

    def fn():
        for i in range(36):
            outs[i] = s["routing_mod"].routing(logits, 4, sm_first=False)

    def check():
        ok = True
        for rd, gather, scatter in outs:
            ok &= finite(rd.gate_scal)
            for t in (gather, scatter):
                tl = t.long()  # uint16 indices: widen before the signed range check
                ok &= bool(((tl >= -1) & (tl < M * 4)).all())  # -1 = padding
        return ok
    return fn, 36, check, {"fused_routing_env": os.environ.get("AITER_GPT_OSS_FUSED_ROUTING")}, None, None


def build_router():
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
    L, N, K = 36, 128, 2880
    g = torch.Generator(device="cuda").manual_seed(11)
    W = [(torch.randn((N, K), dtype=F32, device="cuda", generator=g) * 0.02).to(BF16) for _ in range(L)]
    B = [(torch.randn((N,), dtype=F32, device="cuda", generator=g) * 0.1).to(BF16) for _ in range(L)]
    x = torch.randn((M, K), dtype=F32, device="cuda", generator=g).to(BF16)
    y = torch.empty((M, N), device="cuda", dtype=BF16)

    def fn():
        for i in range(L):
            gemm_a16w16(x, W[i], B[i], BF16, y, backend="gluon")
    ref = x.float() @ W[-1].float().T + B[-1].float()
    return fn, L, lambda: finite(y) and rel_err(y, ref) <= 2e-2, {}, None, None


def build_dense(N, K, quant):
    from aiter.ops.quant import per_token_quant_hip
    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8
    L = 36
    g = torch.Generator(device="cuda").manual_seed(N + K)
    WQ = []
    for _ in range(L):
        w = torch.randn((N, K), dtype=F32, device="cuda", generator=g) * 0.02
        s = w.abs().amax(1).clamp_min(1e-10) / 448.0
        WQ.append(((w / s[:, None]).clamp(-448, 448).to(FP8), s.contiguous(),
                   (torch.randn((N,), dtype=F32, device="cuda", generator=g) * 0.1).to(BF16)))
    x = torch.randn((M, K), dtype=F32, device="cuda", generator=g).to(BF16)
    xq, xs = per_token_quant_hip(x, quant_dtype=FP8)
    y = torch.empty((M, N), device="cuda", dtype=BF16)

    def fn():
        for w, s, b in WQ:
            q, sc = per_token_quant_hip(x, quant_dtype=FP8) if quant else (xq, xs)
            gemm_a8w8(q, w, sc, s, b, BF16, y=y, backend="gluon")
    w, s, b = WQ[-1]
    ref = (xq.float() * xs.reshape(-1, 1)) @ (w.float() * s[:, None]).T + b.float()
    return fn, L, lambda: finite(y) and rel_err(y, ref) <= 2e-2, {"quant_in_class": quant}, None, None


def build_lm_head():
    from aiter.tuned_gemm import tgemm
    g = torch.Generator(device="cuda").manual_seed(5)
    Ws = [(torch.randn((100544, 2880), dtype=F32, device="cuda", generator=g) * 0.02).to(BF16) for _ in range(2)]
    h = torch.randn((M, 2880), dtype=F32, device="cuda", generator=g).to(BF16)
    outs = [None, None]

    def fn():
        for i, w in enumerate(Ws):
            outs[i] = tgemm.mm(h, w)
    return fn, 2, lambda: finite(*outs), {}, None, None


def build_rope_kv():
    import sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache as R
    QH, KH, D, PAGE = 32, 4, 64, 64
    g = torch.Generator(device="cuda").manual_seed(3)
    q = torch.randn((M, QH, D), dtype=F32, device="cuda", generator=g).to(BF16)
    k = torch.randn((M, KH, D), dtype=F32, device="cuda", generator=g).to(BF16)
    v = torch.randn((M, KH, D), dtype=F32, device="cuda", generator=g).to(BF16)
    blocks = M * 2 + 8
    kc = torch.zeros((blocks, PAGE, KH, D), dtype=F32, device="cuda").to(FP8)
    vc = torch.zeros((blocks, PAGE, KH, D), dtype=F32, device="cuda").to(FP8)
    slot = torch.randperm(blocks * PAGE, device="cuda", generator=g)[:M].to(torch.int64)
    pos = torch.randint(0, 32768, (M,), device="cuda", generator=g, dtype=torch.int64)
    inv = 1.0 / (150000 ** (torch.arange(0, D, 2, device="cuda", dtype=F32) / D))
    f = torch.outer(torch.arange(32769, device="cuda", dtype=F32), inv)
    cos_sin = torch.cat([f.cos(), f.sin()], -1).contiguous()
    one = torch.ones((1,), dtype=F32, device="cuda")
    q_out = torch.empty((M, QH, D), device="cuda", dtype=FP8)
    k_out = torch.empty_like(k)
    a = dict(q=q, k=k, v=v, key_cache=kc, value_cache=vc, slot_mapping=slot, pos=pos, cos_sin=cos_sin, k_scale=one,
             v_scale=one, is_neox=True, flash_layout=True, offs=None, q_out=q_out, k_out=k_out, output_zeros=False)
    L = 36

    def fn():
        for _ in range(L):
            R.fused_qk_rope_reshape_and_cache(**a)
    tiled_min = os.environ.get("SGLANG_FUSED_ROPE_KV_TILED_DECODE_MIN_T")
    return fn, L, lambda: finite(q_out, k_out, kc, vc), {"tiled_decode_min_t_env": tiled_min}, None, None


def build_gather():
    from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import _gather_pad_static_fp8
    s = moe_setup()
    g = torch.Generator(device="cuda").manual_seed(9)
    _, gather, _ = s["routing_mod"].routing(torch.randn((M, 128), dtype=F32, device="cuda", generator=g), 4,
                                            sm_first=False)
    hs = torch.randn((M, 2880), dtype=F32, device="cuda", generator=g).to(BF16)
    scale = torch.full((1,), 0.03125, dtype=F32, device="cuda")
    outs = [None] * 36

    def fn():
        for i in range(36):
            outs[i] = _gather_pad_static_fp8(hs, gather, 4, scale, 2944)
    return fn, 36, lambda: finite(*outs), {}, None, None


BUILDERS = dict(
    attn_full=lambda: build_attention(False), attn_swa=lambda: build_attention(True), fc1=build_fc1, fc2=build_fc2,
    routing=build_routing, router=build_router, qkv=lambda: build_dense(2560, 2880, False),
    o_proj=lambda: build_dense(2880, 2048, True), lm_head=build_lm_head, rope_kv=build_rope_kv, gather=build_gather)


def measure(name, smp, secs):
    fn, calls_per_fn, check, prov, fn_audit, audit_ctx = BUILDERS[name]()
    if fn_audit is not None:
        fn_audit()  # eager call under the launch audit
    else:
        fn()
    torch.cuda.synchronize()
    if not check():
        raise RuntimeError("smoke check failed (eager)")
    g = torch.cuda.CUDAGraph()
    if audit_ctx is not None:
        audited_steer, ua, row = audit_ctx
        observed = {}
        with audited_steer(ua, row, observed), torch.cuda.graph(g):
            fn()
        prov["capture_launch"] = json.loads(json.dumps(observed, default=str))
    else:
        with torch.cuda.graph(g):
            fn()
    g.replay()
    torch.cuda.synchronize()
    # size the chunk so a chunk is >= ~20 ms of GPU work
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
    graph_us = e0.elapsed_time(e1) * 1e3
    chunk = max(CHUNK, int(20000 / max(graph_us, 1.0)))
    t_warm = time.time() + 1.0
    while time.time() < t_warm:
        for _ in range(chunk):
            g.replay()
        torch.cuda.synchronize()
    chunks, replays = [], 0
    t0 = time.time()
    while time.time() - t0 < secs:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(chunk):
            g.replay()
        b.record()
        b.synchronize()
        chunks.append(a.elapsed_time(b) * 1e3)
        replays += chunk
    t1 = time.time()
    busy_us = sum(chunks)
    wall_us = (t1 - t0) * 1e6
    duty = busy_us / wall_us
    calls = replays * calls_per_fn
    us = busy_us / calls
    w, mhz, ns = smp.window(t0 + 0.5, t1)
    ok = check()
    row = dict(cls=name, us=us, W=w, MHz=mhz, samples=ns, duty=duty, busy_us=busy_us, wall_us=wall_us,
               phase=[t0, t1], replays=replays, calls=calls, calls_per_graph=calls_per_fn, chunk=chunk,
               graph_us=graph_us, chunk_us=chunks, smoke_after=ok, provenance=prov)
    reasons = []
    if not ok:
        reasons.append("smoke check failed after timing")
    if duty < MIN_DUTY:
        reasons.append(f"duty {duty:.2f} < {MIN_DUTY}")
    if w is None:
        reasons.append(f"{ns} < {MIN_SAMPLES} power samples")
    row["valid"] = not reasons
    row["invalid_reasons"] = reasons
    del g
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="all")
    ap.add_argument("--secs", type=float, default=8.0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    names = list(BUILDERS) if args.classes == "all" else args.classes.split(",")
    env = {k: v for k, v in os.environ.items() if k.startswith(("AITER_", "SGLANG_", "HIP_"))}
    print("env:", env, flush=True)
    smp = Sampler()
    smp.start()
    time.sleep(3)
    t = time.time(); time.sleep(8)
    idle0 = smp.window(t, time.time()) + (t, time.time())
    rows = []
    for name in names:
        try:
            r = measure(name, smp, args.secs)
        except Exception as e:  # noqa: BLE001
            r = dict(cls=name, valid=False, invalid_reasons=[f"{type(e).__name__}: {str(e)[:300]}"])
        rows.append(r)
        if r.get("us") is not None:
            print(f"{name:10s} {r['us']:9.2f} us/call  {r['W'] if r['W'] else float('nan'):7.1f} W  "
                  f"{r['MHz'] if r['MHz'] else float('nan'):6.0f} MHz  duty {r['duty']:.3f}  ({r['samples']} samples)"
                  f"{'' if r['valid'] else '  INVALID: ' + '; '.join(r['invalid_reasons'])}", flush=True)
        else:
            print(f"{name:10s} ERROR/INVALID: {'; '.join(r['invalid_reasons'])}", flush=True)
        torch.cuda.synchronize()
        time.sleep(2)
    t = time.time(); time.sleep(8)
    idle1 = smp.window(t, time.time()) + (t, time.time())
    smp.stop()
    idles = [x[0] for x in (idle0, idle1) if x[0] is not None]
    idle = statistics.fmean(idles) if idles else float("nan")
    print(f"\nidle socket W: before {idle0[0]}, after {idle1[0]} -> {idle:.1f} (GPU index {GPU}). "
          f"Scope: 1x synthetic (one partition loaded, twin idle); not a two-rank serving attribution.\n")
    print("| class | valid | calls/step | us/call | duty | socket W | GFX MHz | samples | uJ/call above idle | "
          "uJ/call gross | us/step | mJ/step above idle | mJ/step gross |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot = [0.0, 0.0, 0.0]
    for r in rows:
        c = CALLS_PER_STEP[r["cls"]]
        r["calls_per_step"] = c
        if not r.get("valid"):
            us = f"{r['us']:.2f}" if r.get("us") is not None else ""
            print(f"| {r['cls']} | **INVALID** ({'; '.join(r['invalid_reasons'])[:80]}) | {c} | {us} | | | | | | | | | |")
            continue
        dyn, gross = (r["W"] - idle) * r["us"], r["W"] * r["us"]
        r.update(idle_W=idle, uJ_above=dyn, uJ_gross=gross)
        tot[0] += c * r["us"]; tot[1] += c * dyn / 1e3; tot[2] += c * gross / 1e3
        print(f"| {r['cls']} | yes | {c} | {r['us']:.2f} | {r['duty']:.3f} | {r['W']:.0f} | {r['MHz']:.0f} | "
              f"{r['samples']} | {dyn:.0f} | {gross:.0f} | {c * r['us']:.0f} | {c * dyn / 1e3:.1f} | "
              f"{c * gross / 1e3:.1f} |")
    print(f"| SUM over VALID classes (1x) | | | | | | | | | | {tot[0]:.0f} | {tot[1]:.1f} | {tot[2]:.1f} |")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(idle_W=idle, idle_phases=[list(idle0), list(idle1)], env=env,
                                                   raw_samples=smp.samples, rows=rows), indent=1, default=str))


if __name__ == "__main__":
    main()
