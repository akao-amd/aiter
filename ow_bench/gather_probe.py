# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1
"""Check the existing public FP8 in-kernel gather before FC1 quant fusion.

This changes no production code. Sorted FP8 inputs are the exact reference.
Graph replay checks every rotated weight bank and records raw timing samples.
"""

import argparse
import importlib
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
    assert_exact,
    make_inputs,
    make_weights,
    up,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 44, 168])
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=["random", "uniform", "tied", "skewed", "concentrated"],
    )
    parser.add_argument(
        "--index-dtypes", nargs="+", choices=["u16", "i32"], default=["u16", "i32"]
    )
    parser.add_argument("--pool", type=int, default=2)
    args = parser.parse_args()
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    routing_mod.is_tdm_avail = lambda: False
    # Hold tile geometry fixed; the production paired-row path rejects gather.
    mod._32K_MOE_UP_ROW_TILES = False
    weights = [make_weights(51 + idx) for idx in range(args.pool)]
    failures = 0

    for batch in args.batches:
        for pattern in args.patterns:
            inputs = make_inputs(batch, pattern)
            x_sorted, scale, rd, scatter = inputs
            gather = torch.argsort(scatter.long())
            x_original = x_sorted[scatter.long().reshape(batch, 4)[:, 0]]
            assert_exact(x_original[gather // 4], x_sorted)
            reference = [up(mod.moe_gemm_a8w4, inputs, weight) for weight in weights]

            def call(weight_idx, index_dtype):
                if index_dtype is None:
                    return up(mod.moe_gemm_a8w4, inputs, weights[weight_idx])
                w, ws, bias, layout = weights[weight_idx][0]
                return mod.moe_gemm_a8w4(
                    x_original,
                    w,
                    None,
                    ws,
                    scale,
                    scale,
                    bias,
                    rd,
                    gather_indx=gather_indices[index_dtype],
                    swizzle_mx_scale=layout,
                    out_dtype=x_original.dtype,
                    apply_swiglu=True,
                    alpha=1.702,
                    limit=7.0,
                    preshuffled=True,
                    backend="gluon",
                )

            gather_indices = {
                "u16": gather.to(torch.uint16),
                "i32": gather.to(torch.int32),
            }

            def bench(index_dtype):
                for idx in range(args.pool):
                    assert_exact(call(idx, index_dtype), reference[idx])
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                outputs = []
                calls = args.pool * 16
                with torch.cuda.graph(graph):
                    for idx in range(calls):
                        outputs.append(call(idx % args.pool, index_dtype))
                for out in outputs:
                    out.view(torch.uint8).fill_(0x7F)
                graph.replay()
                torch.cuda.synchronize()
                for idx in range(args.pool):
                    assert_exact(outputs[idx], reference[idx])
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                values = []
                for _ in range(7):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    start.record()
                    graph.replay()
                    end.record()
                    end.synchronize()
                    values.append(start.elapsed_time(end) * 1000 / calls)
                return dict(median_us=statistics.median(values), samples_us=values)

            before = bench(None)
            for dtype in args.index_dtypes:
                record = dict(
                    brief="v1",
                    batch=batch,
                    pattern=pattern,
                    gather_dtype=dtype,
                    pool=args.pool,
                    a_before=before,
                )
                try:
                    record.update(
                        status="pass", b_gather=bench(dtype), a_after=bench(None)
                    )
                except Exception as error:
                    record.update(status="fail", error=str(error)[-4000:])
                    failures += 1
                print(json.dumps(record), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
