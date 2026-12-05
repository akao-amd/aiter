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
  1. fp8_out x scale vs the bf16-out run, per shift: PASS = RMS error <= 1.25 x the per-token quant path's RMS
     error and <= 5 %, no NaN (the RMS gate; the max-normalized error is reported only)
  2. extreme V: every V code = +448 (and -448), the saturation edge: no NaN, |code| <= 448, and fp8 x v_descale
     matches the bf16-out run within 0.07 (sinks only add to the denominator, so outputs are just below 448)
  3. CUDA-graph replay equals eager (bit for bit) for the fp8 output
Timing (graph, us/call): bf16 out, fp8 out, and bf16 out + per_token_quant_hip (today's o_proj input path).
--shifts k1,k2,...: output_scale = v_descale * 2^-k (power-of-two shift that lifts small outputs out of e4m3
sub-normals); per shift: max-normalized and RMS error vs the bf16 output, share of sub-normal codes, share clipped.
--v-std s: serving-like V (v_descale = 1, raw V ~ N(0, s^2) stored in FP8; the server runs FP8 KV with default
scales 1.0). The per-token quant path's RMS error is printed as the reference to beat.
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
    ap.add_argument("--shifts", default="0", help="comma list: output_scale = v_descale * 2^-shift")
    ap.add_argument("--v-std", type=float, default=0.0,
                    help="if > 0: serving-like V with v_descale = 1 and raw V ~ N(0, v_std^2) stored in FP8")
    args = ap.parse_args()
    shifts = [int(x) for x in args.shifts.split(",")]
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
        if args.v_std > 0:
            one = torch.ones((1,), dtype=torch.float32, device="cuda")
            kwargs["v_descale"] = one
            v = kwargs["v"]
            for b0 in range(0, v.shape[0], 2048):
                b1 = min(v.shape[0], b0 + 2048)
                v[b0:b1] = (torch.randn(v[b0:b1].shape, dtype=torch.float32, device="cuda") * args.v_std).to(FP8)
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

        vs0 = kwargs["v_descale"]
        o16 = torch.empty_like(kwargs["out"])
        o8 = torch.empty(kwargs["out"].shape, dtype=FP8, device="cuda")
        run(o16, None)
        ref = o16.float()
        from aiter.ops.quant import per_token_quant_hip as _ptq
        _xq, _xs = _ptq(o16.view(o16.shape[0], -1), quant_dtype=FP8)
        rms_pt = (((_xq.float() * _xs.reshape(-1, 1)).view_as(ref) - ref).pow(2).mean().sqrt()
                  / ref.pow(2).mean().sqrt()).item()
        for shift in shifts:
            vs = (vs0.float() * 2.0 ** -shift).reshape(-1)
            run(o8, vs)
            torch.cuda.synchronize()
            if name == "full_split2":
                assert_audit(observed, args.batch, True)
            deq = o8.float() * vs.float()
            err = ((deq - ref).abs().max() / ref.abs().max()).item()
            rms = ((deq - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
            sub = (o8.float().abs() < 2.0 ** -6).float().mean().item()
            clip = (o8.float().abs() >= 448.0).float().mean().item()
            nan = bool(torch.isnan(o8.float()).any())
            # PASS = the RMS gate (codexB, NOTE_served_shape_numerical_gates.md): RMS <= 1.25 x the per-token
            # path's RMS and <= 5 %, no NaN; the max-normalized error is reported, not used as the gate.
            p = (not nan) and rms <= 1.25 * rms_pt and rms <= 0.05
            ok_all &= p
            print(f"| {name} shift {shift} | fp8 x scale vs bf16: max-norm err / rms err / sub-normal codes / clipped | "
                  f"{err:.3e} / {rms:.3e} / {100 * sub:.2f} % / {100 * clip:.4f} % (nan={nan}) | {'OK' if p else 'FAIL'} |")
        vs = (vs0.float() * 2.0 ** -shifts[-1]).reshape(-1)
        run(o8, vs)
        torch.cuda.synchronize()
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
        xq, xs = per_token_quant_hip(flat, quant_dtype=FP8)
        ptq = ((xq.float() * xs.reshape(-1, 1)).view_as(ref) - ref)
        print(f"| {name} | reference: per-token quant path rms err | "
              f"{(ptq.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item():.3e} | |")
        print(f"| {name} | us/call: bf16 out / fp8 out / bf16 out + per-token quant | {t16:.2f} / {t8:.2f} / {tq:.2f} | |")
        del g1, g2, g3
        # 2. extreme V (saturation edge, at shift 0: a shift > 0 is only valid below the calibrated max |out|):
        # every V code = +-448 (e4m3fn 0x7E / 0xFE)
        for sign, code in ((1.0, 0x7E), (-1.0, 0xFE)):
            kwargs["v"].view(torch.uint8).fill_(code)
            o8.zero_()
            run(o16, None)
            run(o8, vs0.float().reshape(-1))
            torch.cuda.synchronize()
            codes = o8.float()
            deq = codes * vs0.float()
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
