#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""gpt-oss TP2-32k decode attention writing FP8 directly (out=e4m3, output_scale=v_descale) for the FP8 o_proj,
instead of bf16 + a standalone per-token quant kernel. opt_weekend ow_opus, BRIEF v1 + Amendment 1.

Why a static scale is acceptable: in exact arithmetic the decode output is a convex combination of V rows (the
gpt-oss sink only enlarges the denominator), so |out| / v_descale <= max |V FP8 code| <= 448. The kernel's PV uses
FP8-rounded P while L sums unrounded P, so pre-clamp codes can exceed that bound by a few % (codexA: 462.2 for
constant V code 448); the kernels clamp FP8 outputs to +-448, and the saturation checks below bound the clipping.
e4m3: relative step 2^-4, minimum normal 2^-6, minimum subnormal 2^-9 (x v_descale).

Checks at bs168 ctx32768 page64 fp8 Q/K/V, 32/4 heads, sinks, int64 seq_lens (serving metadata):
  full attention under codexA's split2 launch audit (decode_2h + reduce S=2), and SWA (window_size (127, 0));
  1. fp8_out x v_descale vs the bf16-out run: rel max err <= 0.07 (e4m3 half-step 2^-4 plus bf16 rounding), no NaN
  2. extreme V: every V code = +448 (and -448), the saturation edge: no NaN, |code| <= 448, and fp8 x v_descale
     matches the bf16-out run within 0.07 (sinks only add to the denominator, so outputs are just below 448)
  3. CUDA-graph replay equals eager (bit for bit) for the fp8 output
Timing (graph, us/call): bf16 out, fp8 out, and bf16 out + per_token_quant_hip (today's o_proj input path).
"""
import argparse, importlib, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FP8 = torch.float8_e4m3fn


def graph_us(fn, reps=50):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / reps, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=168)
    ap.add_argument("--context", type=int, default=32768)
    args = ap.parse_args()
    from ow_bench import attention_decode_sweep as sweep
    from ow_bench.attention_primary_split import assert_audit, steer
    from aiter.ops.quant import per_token_quant_hip
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    ok_all = True
    print("| case | check | value | pass |\n|---|---|---|---|")
    for name in ("full_split2", "swa"):
        kwargs, _ = sweep.make_case(args.batch, args.context, FP8, seq_lens_dtype=torch.int64)
        if name == "swa":
            kwargs["window_size"] = (127, 0)
        row = dict(name="split2", producer="default", primary_split=True)
        observed = {}

        def run(out, scale):
            kw = dict(kwargs, out=out)
            if scale is not None:
                kw["output_scale"] = scale
            if name == "full_split2":
                with steer(ua, row, observed):
                    ua.unified_attention(**kw)
            else:
                ua.unified_attention(**kw)

        vs = kwargs["v_descale"]
        o16 = torch.empty_like(kwargs["out"])
        o8 = torch.empty(kwargs["out"].shape, dtype=FP8, device="cuda")
        run(o16, None)
        run(o8, vs)
        torch.cuda.synchronize()
        if name == "full_split2":
            assert_audit(observed, args.batch, True)
        deq = o8.float() * vs.float()
        err = ((deq - o16.float()).abs().max() / o16.float().abs().max()).item()
        nan = bool(torch.isnan(o8.float()).any())
        p = err <= 0.07 and not nan
        ok_all &= p
        print(f"| {name} | fp8 x v_descale vs bf16 out, rel max err | {err:.3e} (nan={nan}) | {'OK' if p else 'FAIL'} |")
        # 3. graph replay == eager
        o8g = torch.empty_like(o8)
        _, g = graph_us(lambda: run(o8g, vs), reps=3)
        same = torch.equal(o8g.view(torch.uint8), o8.view(torch.uint8))
        ok_all &= same
        print(f"| {name} | graph replay == eager (fp8 bits) | {same} | {'OK' if same else 'FAIL'} |")
        del g
        # timing
        t16, g1 = graph_us(lambda: run(o16, None))
        t8, g2 = graph_us(lambda: run(o8, vs))
        flat = o16.view(o16.shape[0], -1)
        tq, g3 = graph_us(lambda: (run(o16, None), per_token_quant_hip(flat, quant_dtype=FP8)))
        print(f"| {name} | us/call: bf16 out / fp8 out / bf16 out + per-token quant | {t16:.2f} / {t8:.2f} / {tq:.2f} | |")
        del g1, g2, g3
        # 2. extreme V (saturation edge): every V code = +-448 (e4m3fn 0x7E / 0xFE)
        for sign, code in ((1.0, 0x7E), (-1.0, 0xFE)):
            kwargs["v"].view(torch.uint8).fill_(code)
            o8.zero_()
            run(o16, None)
            run(o8, vs)
            torch.cuda.synchronize()
            codes = o8.float()
            deq = codes * vs.float()
            err = ((deq - o16.float()).abs().max() / o16.float().abs().max()).item()
            nan = bool(torch.isnan(codes).any())
            inrange = bool((codes.abs() <= 448.0).all())
            p = (not nan) and inrange and err <= 0.07
            ok_all &= p
            print(f"| {name} | V codes all {sign * 448:+.0f}: no NaN, |code|<=448, vs bf16 | nan={nan} "
                  f"range [{codes.min().item():.1f}, {codes.max().item():.1f}] err {err:.2e} | {'OK' if p else 'FAIL'} |")
        del kwargs
        torch.cuda.empty_cache()
    print("\nALL PASSED" if ok_all else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
