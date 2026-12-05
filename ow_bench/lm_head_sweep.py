#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""gpt-oss lm_head (TP2: N=100544, K=2880, bf16) decode sweep on gfx1250: production route vs gluon a16w16
tiles (incl. one M tile, BLOCK_M 256) vs an FP8 (a8w8 ptpc) lm_head. opt_weekend ow_opus, BRIEF v1.

Production call (sglang logits_processor): aiter.tuned_gemm.tgemm.mm(hidden [M, 2880] bf16, W [100544, 2880] bf16)
-> today an opus_gemm row of gptoss_bf16_tuned_gemm.csv (a 96-row tile: 2 M tiles at M=168).

Timing: CUDA graph of one call alternating over C distinct weight copies (C*579 MB, cold like the model), R replays.
Correctness: bf16 candidates vs an fp32 reference (max|y-ref|/max|ref| <= 1e-2). FP8 candidate: same metric, plus
top-1 agreement with the bf16 production logits over the M rows, and the max |logit| error; numerics differ, so
the FP8 lm_head needs the e2e GSM8K gate before any use.

python ow_bench/lm_head_sweep.py [--ms 168,44,8] [--copies 2] [--reps 20] [--fp8] [--json out.json]
"""
import argparse, itertools, json, time, traceback

import torch

N_DEFAULT, K = 100544, 2880
FP8 = torch.float8_e4m3fn


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / reps, g


def a16w16_cands(M):
    out = []
    for bm, bn, bk, nb, nw, kt in itertools.product((64, 128, 256), (64, 128, 256), (64, 128), (2, 3, 4), (4, 8),
                                                   ("bandwidth_bound", "compute_bound")):
        if bm < min(M, 64) or (M <= 64 and bm > 64) or (M > 64 and bm < 128):
            continue
        if bm * bn / (nw * 32) > 256:
            continue
        if nb * (bm + bn) * bk * 2 > 256 * 1024:
            continue
        if kt == "compute_bound" and nb < 2:
            continue
        out.append(dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_BUFFERS=nb, num_warps=nw, waves_per_eu=0,
                        kernel_type=kt))
    return out


def tag(c):
    return "BM{BLOCK_M}_BN{BLOCK_N}_BK{BLOCK_K}_NB{NUM_BUFFERS}_W{num_warps}_{kt}".format(
        kt="bw" if c["kernel_type"] == "bandwidth_bound" else "cb", **c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="168,44,8")
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--fp8", action="store_true", help="also time/check an FP8 a8w8 lm_head")
    ap.add_argument("--max-configs", type=int, default=0)
    ap.add_argument("--json", default="lm_head_sweep.json")
    args = ap.parse_args()
    from aiter.tuned_gemm import tgemm
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import _gemm_a16w16_native
    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

    dev = torch.device("cuda")
    N = args.n
    torch.manual_seed(0)
    Ws = [(torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16) for _ in range(args.copies)]
    wbytes = N * K * 2
    results = []
    for M in [int(m) for m in args.ms.split(",")]:
        h = torch.randn(M, K, device=dev).to(torch.bfloat16)
        ref = h.float() @ Ws[-1].float().T  # the last copy is what the last replay writes
        y = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        rows = []

        def record(name, fn, out, extra=None, tol=1e-2):
            r = dict(M=M, N=N, cand=name)
            try:
                us, g = timed(fn, args.reps)
                o = out() if callable(out) else out
                err = ((o.float() - ref).abs().max() / ref.abs().max()).item()
                r.update(us=us, tbps=wbytes / us / 1e6, err=err, ok=bool(err <= tol), **(extra or {}))
                del g
            except Exception as e:  # noqa: BLE001
                r.update(us=None, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            rows.append(r)
            print(f"M{M:4d} {name:44s} " + (f"{r['us']:8.1f} us {r['tbps']:5.2f} TB/s err {r['err']:.1e} "
                                             f"{'OK' if r['ok'] else 'FAIL'}" if r.get("us") else r.get("error", "")),
                  flush=True)
            return r

        def alt(f):
            def fn():  # the graph captures every copy in turn: C launches per replay, report per launch
                for w in Ws:
                    f(w)
            return fn

        # 1. production route (tgemm -> tuned csv row: opus today)
        prod_out = {}

        def prod(w):
            prod_out["y"] = tgemm.mm(h, w)
        r = record("prod tgemm.mm", alt(prod), lambda: prod_out["y"])
        if r.get("us"):
            r["us"] /= args.copies
            r["tbps"] *= args.copies
        prod_logits = prod_out.get("y")

        # 2. gluon a16w16, tuned table and explicit tiles
        def a16(cfg):
            def f(w):
                # the native entry takes the config serialized (json), as aiter's routed op passes it
                _gemm_a16w16_native(h, w, None, torch.bfloat16, y, None if cfg is None else json.dumps(cfg), None, False,
                                    "bandwidth_bound", "gluon", False)
            return f
        cands = [None] + a16w16_cands(M)
        if args.max_configs:
            cands = cands[: args.max_configs + 1]
        for cfg in cands:
            r = record("a16w16 " + ("tuned-table" if cfg is None else tag(cfg)), alt(a16(cfg)), y,
                       dict(config=cfg))
            if r.get("us"):
                r["us"] /= args.copies
                r["tbps"] *= args.copies

        # 3. FP8 lm_head: per-channel e4m3 weights, per-token e4m3 activations (the dense-FP8 contract)
        if args.fp8:
            from aiter.ops.quant import per_token_quant_hip
            wq = []
            for w in Ws:
                s = (w.float().abs().amax(1).clamp_min(1e-10) / 448.0)
                wq.append(((w.float() / s[:, None]).clamp(-448, 448).to(FP8), s.contiguous()))
            y8 = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
            fp8_bytes = N * K
            for cfg in [None]:
                def f8():
                    for q, s in wq:
                        xq, xs = per_token_quant_hip(h, quant_dtype=FP8)
                        gemm_a8w8(xq, q, xs, s, None, torch.bfloat16, y=y8, config=cfg, backend="gluon")
                r = record("fp8 a8w8 tuned-table (+per-token quant)", f8, y8, tol=6e-2)
                if r.get("us"):
                    r["us"] /= args.copies
                    r["tbps"] = fp8_bytes / r["us"] / 1e6
                    if prod_logits is not None:
                        top1 = (y8.float().argmax(1) == prod_logits.float().argmax(1)).float().mean().item()
                        r["top1_agree_vs_prod"] = top1
                        r["max_abs_logit_err"] = (y8.float() - prod_logits.float()).abs().max().item()
                        print(f"      fp8 top-1 agreement vs prod {top1:.3f}, max |dlogit| "
                              f"{r['max_abs_logit_err']:.3e}", flush=True)
        results += rows
        good = sorted([r for r in rows if r.get("ok")], key=lambda r: r["us"])
        base = next((r for r in rows if r["cand"] == "prod tgemm.mm"), None)
        print(f"\n## lm_head M={M} N={N} K={K}: production {base and base.get('us') and round(base['us'], 1)} us")
        print("| rank | candidate | us | TB/s (weight bytes) | err | vs prod |\n|---:|---|---:|---:|---:|---:|")
        for i, r in enumerate(good[:12]):
            sp = f"{base['us'] / r['us']:.2f}x" if base and base.get("us") else ""
            print(f"| {i + 1} | {r['cand']} | {r['us']:.1f} | {r['tbps']:.2f} | {r['err']:.1e} | {sp} |")
        print(flush=True)
        with open(args.json, "w") as fjs:
            json.dump(results, fjs, indent=1)


if __name__ == "__main__":
    main()
