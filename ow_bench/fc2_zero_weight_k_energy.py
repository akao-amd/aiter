# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1; controller lane v2.1
"""Measure declared zero FC2 weight padding in recovered power phases."""

import argparse
from contextlib import contextmanager
from functools import partial
import importlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from unittest.mock import patch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--operation", choices=["full_moe"], default="full_moe")
    parser.add_argument(
        "--patterns",
        nargs="+",
        choices=["random", "uniform", "tied", "skewed", "concentrated"],
        default=["random", "uniform", "tied", "skewed", "concentrated"],
    )
    parser.add_argument(
        "--timing-patterns", nargs="+", default=["random", "skewed", "concentrated"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power-output", type=Path)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--fc2-activation-cache", action="store_true")
    args = parser.parse_args()
    if min(args.pool, args.calls, args.rounds) < 1 or args.calls % args.pool:
        parser.error("Pool/calls/rounds must be positive; calls a multiple of pool")
    if not math.isfinite(args.seconds) or not 3 <= args.seconds <= 30:
        parser.error("Power phase seconds must be finite and in [3,30]")
    if any(p not in args.patterns for p in args.timing_patterns):
        parser.error("Timing patterns must also be checked")
    return args


def candidate_configs(args):
    if args.fc2_activation_cache:
        return [
            dict(
                block_m=16,
                block_n=256,
                block_k=256,
                num_buffers=1 if enabled else 2,
                num_warps=4,
                row_tile_factor=1,
                weight_k_limit=1440,
                cache_activations=enabled,
                persistent_iters=2 if enabled else 1,
            )
            for enabled in (False, True)
        ]
    return [
        dict(
            block_m=16,
            block_n=256,
            block_k=256,
            num_buffers=2,
            num_warps=4,
            row_tile_factor=1,
            weight_k_limit=limit,
        )
        for limit in (0, 1440)
    ]


def work_proxy(hist, candidate):
    """FC2 logical byte requests only; measured gross energy includes full MoE."""
    tiles = sum((count + 15) // 16 for count in hist)
    weight_k = candidate.get("weight_k_limit") or 1536
    return dict(
        active_experts=sum(count > 0 for count in hist),
        compute_row_tiles=tiles,
        compute_ctas=tiles * 12 // candidate.get("persistent_iters", 1),
        padded_matrix_rows=tiles * 16,
        padded_k=1536,
        weight_read_k=weight_k,
        matrix_flops_proxy=2 * tiles * 16 * 2880 * 1536,
        weight_bytes_proxy=tiles * 2880 * weight_k // 2,
        weight_scale_bytes_proxy=tiles * 2880 * 1536 // 32,
        activation_bytes_proxy=sum(hist)
        * 1536
        * 12
        // candidate.get("persistent_iters", 1),
    )


def main():
    args = parse_args()
    configs = candidate_configs(args)
    if not configs:
        raise ValueError("No selected candidate matches filters")
    if args.describe:
        print(
            json.dumps(
                dict(
                    brief="v1 + Amendment 1",
                    batch=168,
                    candidates=configs,
                    candidate_set=(
                        "activation_cache_B12_nb1"
                        if args.fc2_activation_cache
                        else "zero_weight_K_B8"
                    ),
                    operation=args.operation,
                    phase_seconds=args.seconds,
                    exclusive="gpus: 1x",
                    timing_rows=len(configs) * len(args.timing_patterns) * args.rounds,
                )
            )
        )
        return
    if args.output.exists():
        raise FileExistsError("Preserve previous evidence; use a new output path")

    import torch
    import triton

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if args.fc2_activation_cache:
        from ow_bench.fc2_activation_cache_audit import LaunchAudit
    else:
        from ow_bench.fc2_zero_weight_k_audit import LaunchAudit
    from ow_bench.power_sample import PowerSampler
    from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
        assert_exact,
        down,
        make_inputs,
        make_weights,
        up,
    )
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    assert get_arch() == "gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    routing_mod.is_tdm_avail = lambda: False
    stock_config = mod.get_kernel_config_gluon
    kernel = mod._moe_gemm_a8w4_decode_gluon
    mod._32K_MOE_UP_ROW_TILES = True
    weights = [make_weights(51 + bank) for bank in range(args.pool)]
    cases = {pattern: make_inputs(168, pattern) for pattern in args.patterns}
    rd = next(iter(cases.values()))[2]
    baseline = stock_config(672, 2880, 1536, rd)
    baseline_effective = dict(baseline, row_tile_factor=1, weight_k_limit=0)
    if args.fc2_activation_cache:
        baseline_effective.update(weight_k_limit=1440, cache_activations=False)
    assert tuple(
        baseline_effective[key]
        for key in ("block_m", "block_n", "block_k", "num_buffers", "num_warps")
    ) == (16, 256, 256, 2, 4)
    mod._GPT_OSS_SPARSE_FC1_WMMA = True
    mod._GPT_OSS_SPARSE_FC1_EPILOGUE = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    padding_decl = None

    def save(record):
        with args.output.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def call(bank, case, full=False):
        result = up(partial(mod.moe_gemm_a8w4, zero_padded_N=2880), case, weights[bank])
        return (
            down(
                partial(mod.moe_gemm_a8w4, zero_padded_K=padding_decl),
                result,
                case,
                weights[bank],
                True,
            )
            if full
            else result
        )

    @contextmanager
    def configured(candidate=None):
        nonlocal padding_decl
        effective = dict(baseline_effective)
        effective["weight_k_limit"] = (
            candidate["weight_k_limit"]
            if candidate
            else baseline_effective["weight_k_limit"]
        )
        if args.fc2_activation_cache:
            effective["cache_activations"] = (
                candidate["cache_activations"] if candidate else False
            )
            effective["persistent_iters"] = 2 if effective["cache_activations"] else 1
            effective["num_buffers"] = 1 if effective["cache_activations"] else 2
            audit = LaunchAudit(effective)
        else:
            audit = LaunchAudit(kernel, effective)
        previous_decl = padding_decl
        padding_decl = effective["weight_k_limit"] or None
        try:
            if args.fc2_activation_cache:
                with patch.object(
                    mod, "_moe_gemm_a8w4_decode_gluon", audit.wrap(kernel)
                ), patch.object(
                    mod,
                    "_moe_gemm_a8w4_decode_persistent_gluon",
                    audit.wrap(mod._moe_gemm_a8w4_decode_persistent_gluon, True),
                ), patch.object(
                    mod, "_GPT_OSS_FC2_ACTIVATION_CACHE", effective["cache_activations"]
                ):
                    yield effective, audit
            else:
                with patch.object(mod, "_moe_gemm_a8w4_decode_gluon", audit):
                    yield effective, audit
        finally:
            padding_decl = previous_decl

    with configured():
        stock = {
            pattern: [
                [call(bank, case, full) for full in (False, True)]
                for bank in range(args.pool)
            ]
            for pattern, case in cases.items()
        }
    for candidate in configs:
        with configured(candidate) as (effective, audit):
            for pattern, case in cases.items():
                for bank in range(args.pool):
                    for full in (False, True):
                        assert_exact(
                            call(bank, case, full), stock[pattern][bank][int(full)]
                        )
            save(
                dict(
                    brief="v1 + Amendment 1",
                    kind="correctness",
                    candidate=candidate,
                    effective_config=effective,
                    launch_audit=audit.summary(),
                    status="pass",
                    patterns=args.patterns,
                    banks=args.pool,
                    intermediate_final_exact=True,
                )
            )

    full = args.operation == "full_moe"
    histograms = {
        pattern: case[2].expt_hist.tolist() for pattern, case in cases.items()
    }

    def capture(case, expected):
        for bank in range(args.pool):
            call(bank, case, full)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [call(idx % args.pool, case, full) for idx in range(args.calls)]
        for out in outputs:
            out.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for idx, out in enumerate(outputs):
            assert_exact(out, expected[idx % args.pool][int(full)])
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        return graph, outputs

    def measure(case, expected, candidate, phase_id):
        with configured(candidate) as (effective, audit):
            graph, outputs = capture(case, expected)
            start_epoch = time.time()
            begin = time.monotonic()
            save(
                dict(
                    brief="v1 + Amendment 1",
                    kind="phase_start",
                    phase=phase_id,
                    epoch_s=start_epoch,
                    effective_config=effective,
                )
            )
            samples = []
            batches = 0
            gpu_ms = 0.0
            while time.monotonic() - begin < args.seconds:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(8):
                    graph.replay()
                end.record()
                # Bound queued GPU work so wall-time phases match power windows.
                end.synchronize()
                elapsed = start.elapsed_time(end)
                gpu_ms += elapsed
                batches += 1
                samples.append(elapsed * 1000 / (args.calls * 8))
            end_epoch = time.time()
            save(
                dict(
                    brief="v1 + Amendment 1",
                    kind="phase_end",
                    phase=phase_id,
                    epoch_s=end_epoch,
                    begin_epoch_s=start_epoch,
                )
            )
            for idx, out in enumerate(outputs):
                assert_exact(out, expected[idx % args.pool][int(full)])
            graph.reset()
            return dict(
                median_us=statistics.median(samples),
                samples_us=samples,
                start_epoch_s=start_epoch,
                end_epoch_s=end_epoch,
                gpu_ms=gpu_ms,
                calls=batches * 8 * args.calls,
                effective_config=effective,
                launch_audit=audit.summary(),
            )

    schedule = [
        (pattern, candidate)
        for pattern in args.timing_patterns
        for candidate in configs
    ]
    rng = random.Random(1205)
    power_output = args.power_output or args.output.with_suffix(".power.jsonl")
    with PowerSampler(power_output):
        for round_id in range(args.rounds):
            rng.shuffle(schedule)
            for pattern, candidate in schedule:
                variant = (
                    f"cache{int(candidate['cache_activations'])}"
                    if args.fc2_activation_cache
                    else f"wk{candidate['weight_k_limit']}"
                )
                name = f"r{round_id}_{pattern}_{variant}"
                case, expected = cases[pattern], stock[pattern]
                before = measure(case, expected, None, name + "_A1")
                result = measure(case, expected, candidate, name + "_B")
                after = measure(case, expected, None, name + "_A2")
                save(
                    dict(
                        brief="v1 + Amendment 1",
                        kind="energy_timing",
                        status="pass",
                        batch=168,
                        round=round_id,
                        pattern=pattern,
                        candidate=candidate,
                        candidate_set=(
                            "activation_cache_B12_nb1"
                            if args.fc2_activation_cache
                            else "zero_weight_K"
                        ),
                        work_proxy=work_proxy(histograms[pattern], candidate),
                        baseline_work_proxy=work_proxy(
                            histograms[pattern],
                            dict(
                                block_n=baseline_effective["block_n"],
                                block_k=baseline_effective["block_k"],
                                row_tile_factor=baseline_effective["row_tile_factor"],
                                weight_k_limit=baseline_effective["weight_k_limit"],
                                persistent_iters=baseline_effective.get(
                                    "persistent_iters", 1
                                ),
                            ),
                        ),
                        operation=args.operation,
                        baseline_config=baseline,
                        baseline_effective_config=baseline_effective,
                        effective_config=result["effective_config"],
                        launch_audit=result["launch_audit"],
                        pool=args.pool,
                        a_before=before,
                        b_fused=result,
                        a_after=after,
                        torch=torch.__version__,
                        triton=triton.__version__,
                        note="Join runner power samples by epoch; isolated latency alone is not the objective",
                    )
                )


if __name__ == "__main__":
    main()
