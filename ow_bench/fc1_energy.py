# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1; controller lane v2.1
"""Measure validated FC1 tile choices in long phases for runner power sampling."""

import argparse
from contextlib import contextmanager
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
    parser.add_argument("--block-n", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--block-k", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--buffers", nargs="+", type=int, default=[2, 3])
    parser.add_argument(
        "--candidate-set",
        choices=["paired", "row_work", "sparse_wmma", "sparse_epilogue"],
        default="paired",
    )
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--operation", choices=["fc1", "full_moe"], default="full_moe")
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
    args = parser.parse_args()
    if any(n not in (128, 256) for n in args.block_n) or any(
        k not in (128, 256) for k in args.block_k
    ):
        parser.error("Only the BN/BK128/256 values are supported")
    if any(b not in (2, 3) for b in args.buffers):
        parser.error("Only buffer counts2/3 are supported")
    if min(args.pool, args.calls, args.rounds) < 1 or args.calls % args.pool:
        parser.error("Pool/calls/rounds must be positive; calls a multiple of pool")
    if not math.isfinite(args.seconds) or not 3 <= args.seconds <= 30:
        parser.error("Power phase seconds must be finite and in [3,30]")
    if any(p not in args.patterns for p in args.timing_patterns):
        parser.error("Timing patterns must also be checked")
    return args


def candidate_configs(args):
    # Tile choices passed REQ08; sparse WMMA needs its own GPU correctness gate.
    choices = (
        [(128, 128, 3, 2), (128, 128, 3, 1), (256, 128, 2, 1)]
        if args.candidate_set == "row_work"
        else [(128, 128, 3, 2), (256, 128, 2, 2), (256, 256, 2, 2)]
    )
    result = [
        dict(block_n=n, block_k=k, num_buffers=b, num_warps=4, row_tile_factor=f)
        for n, k, b, f in choices
        if n in args.block_n and k in args.block_k and b in args.buffers
    ]
    if args.candidate_set == "sparse_wmma":
        choices = [(128, 128, 3, False), (128, 128, 3, True), (256, 128, 2, True)]
        result = [
            dict(
                block_n=n,
                block_k=k,
                num_buffers=b,
                num_warps=4,
                row_tile_factor=2,
                sparse_row_wmma=enabled,
            )
            for n, k, b, enabled in choices
            if n in args.block_n and k in args.block_k and b in args.buffers
        ]
    if args.candidate_set == "sparse_epilogue":
        result = [
            dict(
                block_n=128,
                block_k=128,
                num_buffers=3,
                num_warps=4,
                row_tile_factor=2,
                sparse_row_wmma=wmma,
                sparse_row_epilogue=epilogue,
            )
            for wmma, epilogue in (
                (False, False),
                (True, False),
                (False, True),
                (True, True),
            )
            if 128 in args.block_n and 128 in args.block_k and 3 in args.buffers
        ]
    return result


def candidate_lookup(stock_config, candidate):
    def lookup(*pos, **kwargs):
        cfg = stock_config(*pos, **kwargs)
        if candidate is not None and pos[1:3] == (3072, 2944):
            cfg = dict(cfg)
            cfg.update(
                block_n=candidate["block_n"],
                block_k=candidate["block_k"],
                num_buffers=candidate["num_buffers"],
                num_warps=4,
                persistent_iters=1,
            )
            if candidate["row_tile_factor"] == 2:
                cfg["up_row_tiles"] = dict(
                    factor=2,
                    block_n=candidate["block_n"],
                    block_k=candidate["block_k"],
                    num_buffers=candidate["num_buffers"],
                )
        return cfg

    return lookup


def work_proxy(hist, candidate):
    """Count useful tile work; exclude early-return routing-map programs."""
    bm = 16 * candidate["row_tile_factor"]
    tiles = sum((count + bm - 1) // bm for count in hist)
    padded_k = math.ceil(2944 / candidate["block_k"]) * candidate["block_k"]
    matrix_rows = tiles * bm
    if candidate.get("sparse_row_wmma"):
        matrix_rows = sum((count + 15) // 16 * 16 for count in hist)
    epilogue_rows = tiles * bm
    if candidate.get("sparse_row_epilogue"):
        epilogue_rows = sum((count + 15) // 16 * 16 for count in hist)
    return dict(
        active_experts=sum(count > 0 for count in hist),
        compute_row_tiles=tiles,
        compute_ctas=tiles * (3072 // candidate["block_n"]),
        padded_matrix_rows=matrix_rows,
        padded_k=padded_k,
        matrix_flops_proxy=2 * matrix_rows * 3072 * padded_k,
        epilogue_elements_proxy=epilogue_rows * 1536,
        weight_bytes_proxy=tiles * 3072 * padded_k // 2,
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
                    candidate_set=args.candidate_set,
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
    from ow_bench.fc1_launch_audit import LaunchAudit, effective_config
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
    baseline = stock_config(672, 3072, 2944, rd)
    baseline_effective = effective_config(baseline, True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save(record):
        with args.output.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def call(bank, case, full=False):
        result = up(mod.moe_gemm_a8w4, case, weights[bank])
        return (
            down(mod.moe_gemm_a8w4, result, case, weights[bank], True)
            if full
            else result
        )

    @contextmanager
    def configured(candidate=None):
        lookup = candidate_lookup(stock_config, candidate)
        paired = candidate is None or candidate["row_tile_factor"] == 2
        effective = effective_config(lookup(672, 3072, 2944, rd), paired)
        sparse = bool(candidate and candidate.get("sparse_row_wmma"))
        effective["sparse_row_wmma"] = sparse
        epilogue = bool(candidate and candidate.get("sparse_row_epilogue"))
        effective["sparse_row_epilogue"] = epilogue
        effective["packed_epilogue_store"] = epilogue
        audit = LaunchAudit(kernel, effective)
        with patch.object(mod, "get_kernel_config_gluon", lookup), patch.object(
            mod, "_moe_gemm_a8w4_decode_gluon", audit
        ), patch.object(mod, "_32K_MOE_UP_ROW_TILES", paired), patch.object(
            mod, "_GPT_OSS_SPARSE_FC1_WMMA", sparse
        ), patch.object(
            mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", epilogue
        ):
            yield effective, audit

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
                name = f"r{round_id}_{pattern}_n{candidate['block_n']}k{candidate['block_k']}b{candidate['num_buffers']}r{candidate['row_tile_factor']}s{int(candidate.get('sparse_row_wmma', False))}e{int(candidate.get('sparse_row_epilogue', False))}"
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
                        candidate_set=args.candidate_set,
                        work_proxy=work_proxy(histograms[pattern], candidate),
                        baseline_work_proxy=work_proxy(
                            histograms[pattern],
                            dict(
                                block_n=baseline_effective["block_n"],
                                block_k=baseline_effective["block_k"],
                                row_tile_factor=baseline_effective["row_tile_factor"],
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
