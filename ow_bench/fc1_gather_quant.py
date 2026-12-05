# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1
"""Compare serving gather/quant plus FC1 with in-kernel gathered quantization."""

import argparse
import json
import statistics
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[44, 168])
    parser.add_argument(
        "--patterns", nargs="+", default=["random", "concentrated", "skewed"]
    )
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if args.pool < 1:
        parser.error("--pool must be positive")
    if args.describe:
        print(
            json.dumps(
                dict(
                    brief="v1",
                    source_k=2880,
                    padded_k=2944,
                    n=3072,
                    batches=args.batches,
                    patterns=args.patterns,
                    pool=args.pool,
                    baseline="SGLang fused gather/pad/static FP8 plus public FC1",
                    candidate="public FC1 gather_quant_k=2944",
                )
            )
        )
        return

    import importlib

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from op_tests.triton_tests.moe.test_moe_a8w4_gather_quant import (
        gathered_up,
        make_gather_inputs,
        sorted_inputs,
    )
    from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
        assert_exact,
        make_weights,
        up,
    )
    from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
        _gather_pad_static_fp8,
    )

    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    routing_mod.is_tdm_avail = lambda: False
    weights = [make_weights(51 + idx) for idx in range(args.pool)]
    failures = 0
    for batch in args.batches:
        for pattern in args.patterns:
            inputs = make_gather_inputs(batch, pattern, 2880)
            stock_inputs = sorted_inputs(inputs)
            x, scale, rd, scatter, gather = inputs
            typed_inputs = {
                dtype: (x, scale, rd, scatter, gather.to(dtype))
                for dtype in (torch.uint16, torch.int32)
            }
            baseline_q = _gather_pad_static_fp8(x, gather, 4, scale, 2944)
            assert_exact(baseline_q, stock_inputs[0])
            for paired in (False, True) if batch == 168 else (False,):
                mod._32K_MOE_UP_ROW_TILES = paired
                reference = [
                    up(mod.moe_gemm_a8w4, stock_inputs, weight) for weight in weights
                ]

                def call(bank, index_dtype):
                    if index_dtype is None:
                        q = _gather_pad_static_fp8(x, gather, 4, scale, 2944)
                        return up(
                            mod.moe_gemm_a8w4, (q, scale, rd, scatter), weights[bank]
                        )
                    return gathered_up(
                        mod.moe_gemm_a8w4,
                        typed_inputs[index_dtype],
                        weights[bank],
                        index_dtype,
                    )

                def bench(index_dtype):
                    for bank in range(args.pool):
                        assert_exact(call(bank, index_dtype), reference[bank])
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    outputs = []
                    calls = args.pool * 8
                    with torch.cuda.graph(graph):
                        for idx in range(calls):
                            outputs.append(call(idx % args.pool, index_dtype))
                    for out in outputs:
                        out.view(torch.uint8).fill_(0x7F)
                    graph.replay()
                    torch.cuda.synchronize()
                    for idx, out in enumerate(outputs):
                        assert_exact(out, reference[idx % args.pool])
                    for _ in range(3):
                        graph.replay()
                    torch.cuda.synchronize()
                    samples = []
                    for _ in range(7):
                        start, end = (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        start.record()
                        graph.replay()
                        end.record()
                        end.synchronize()
                        samples.append(start.elapsed_time(end) * 1000 / calls)
                    for idx, out in enumerate(outputs):
                        assert_exact(out, reference[idx % args.pool])
                    graph.reset()
                    return dict(
                        median_us=statistics.median(samples), samples_us=samples
                    )

                before = bench(None)
                for dtype in (torch.uint16, torch.int32):
                    record = dict(
                        brief="v1",
                        batch=batch,
                        pattern=pattern,
                        paired=paired,
                        gather_dtype=str(dtype),
                        pool=args.pool,
                        a_before=before,
                    )
                    try:
                        record.update(status="pass", b_fused=bench(dtype))
                    except Exception as error:
                        record.update(status="fail", error=str(error)[-4000:])
                        failures += 1
                    record["a_after"] = bench(None)
                    print(json.dumps(record), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
