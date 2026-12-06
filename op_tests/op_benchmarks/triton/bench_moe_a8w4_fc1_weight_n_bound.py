# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""FC1 N-bound timing with RotatingBufferBench; gross-J decisions use REQ replay."""

import argparse
from itertools import count
from unittest.mock import patch

import torch

from aiter import logger
from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.moe.test_moe_a8w4_fc1_weight_n_bound import make_bench_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern", choices=("random", "skewed", "concentrated"), default="skewed"
    )
    args = parser.parse_args()
    seeds = count(651)
    bench = RotatingBufferBench()
    bench.min_pool_len = bench.max_pool_len = 4
    bench.build_pool(
        [lambda: make_bench_inputs(next(seeds), args.pattern)],
        [("x", "w", "w_scales", "scale", "bias", "routing_data")],
    )

    def call(x, w, w_scales, scale, bias, routing_data):
        return moe.moe_gemm_a8w4(
            x,
            w,
            None,
            w_scales,
            scale,
            scale,
            bias,
            routing_data,
            swizzle_mx_scale="GFX1250_SCALE",
            out_dtype=torch.float8_e4m3fn,
            apply_swiglu=True,
            alpha=1.702,
            limit=7.0,
            preshuffled=True,
            backend="gluon",
            zero_padded_N=2880,
        )

    for enabled in (False, True, False):
        with patch.object(moe, "_FC1_WEIGHT_N_BOUND", enabled), patch.object(
            moe, "_32K_MOE_UP_ROW_TILES", True
        ), patch.object(moe, "_GPT_OSS_SPARSE_FC1_WMMA", True), patch.object(
            moe, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True
        ):
            us = bench.bench(call) * 1000
        logger.info(
            "weight_n_bound=%s pattern=%s latency_us=%s", enabled, args.pattern, us
        )


if __name__ == "__main__":
    main()
