# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1; controller lane v2.1
"""Measure validated MoE tile choices in recovered power phases."""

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
    parser.add_argument("--projection", choices=["fc1", "fc2"], default="fc1")
    parser.add_argument("--block-n", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--block-k", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--buffers", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument(
        "--candidate-set",
        choices=["paired", "row_work", "sparse_wmma", "sparse_epilogue", "fc2_tiles"],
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
    if any(b not in (1, 2, 3) for b in args.buffers):
        parser.error("Only buffer counts1/2/3 are supported")
    if (args.projection == "fc2") != (args.candidate_set == "fc2_tiles"):
        parser.error("FC2 requires --candidate-set fc2_tiles; other sets require FC1")
    if args.projection == "fc2" and args.operation != "full_moe":
        parser.error("FC2 energy requires --operation full_moe")
    if min(args.pool, args.calls, args.rounds) < 1 or args.calls % args.pool:
        parser.error("Pool/calls/rounds must be positive; calls a multiple of pool")
    if not math.isfinite(args.seconds) or not 3 <= args.seconds <= 30:
        parser.error("Power phase seconds must be finite and in [3,30]")
    if any(p not in args.patterns for p in args.timing_patterns):
        parser.error("Timing patterns must also be checked")
    return args


def candidate_configs(args):
    if getattr(args, "projection", "fc1") == "fc2":
        return [
            dict(block_n=n, block_k=k, num_buffers=b, num_warps=w, row_tile_factor=1)
            for n, k, b, w in (
                (256, 256, 2, 4),
                (128, 128, 3, 2),
                (128, 128, 3, 4),
                (256, 256, 1, 2),
            )
            if n in args.block_n and k in args.block_k and b in args.buffers
        ]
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


def candidate_lookup(stock_config, candidate, projection="fc1"):
    def lookup(*pos, **kwargs):
        cfg = stock_config(*pos, **kwargs)
        shape = (2880, 1536) if projection == "fc2" else (3072, 2944)
        if candidate is not None and pos[1:3] == shape:
            cfg = dict(cfg)
            cfg.update(
                block_n=candidate["block_n"],
                block_k=candidate["block_k"],
                num_buffers=candidate["num_buffers"],
                num_warps=candidate["num_warps"],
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


def work_proxy(hist, candidate, projection="fc1"):
    """Count useful tile work; exclude early-return routing-map programs."""
    if projection == "fc2":
        up_tiles = sum((count + 31) // 32 for count in hist)
        down_tiles = sum((count + 15) // 16 for count in hist)
        ntiles = math.ceil(2880 / candidate["block_n"])
        return dict(
            active_experts=sum(count > 0 for count in hist),
            fc1_row_tiles=up_tiles,
            fc2_row_tiles=down_tiles,
            fc1_ctas=up_tiles * 24,
            fc2_ctas=down_tiles * ntiles,
            fc1_weight_bytes_proxy=up_tiles * 3072 * 2944 // 2,
            fc2_weight_bytes_proxy=down_tiles * 2880 * 1536 // 2,
            fc2_padded_matrix_columns=ntiles * candidate["block_n"],
            fc2_activation_tile_bytes_proxy=down_tiles * 16 * 1536 * ntiles,
            note="Logical weight bytes exclude masked columns; activation tile reloads are not measured HBM bytes.",
        )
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
                    projection=args.projection,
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
    from op_tests.triton_tests.moe.moe_test_utils import make_expert_boundary_inputs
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
    if args.projection == "fc2":
        mod._GPT_OSS_SPARSE_FC1_WMMA = True
        mod._GPT_OSS_SPARSE_FC1_EPILOGUE = True
    weights = [make_weights(51 + bank) for bank in range(args.pool)]
    cases = {pattern: make_inputs(168, pattern) for pattern in args.patterns}
    if args.projection == "fc2":
        cases.update(
            {
                f"boundary{count}": make_expert_boundary_inputs(count)
                for count in (1, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 168)
            }
        )
    rd = next(iter(cases.values()))[2]
    baseline_up = stock_config(672, 3072, 2944, rd)
    baseline = (
        stock_config(672, 2880, 1536, rd) if args.projection == "fc2" else baseline_up
    )
    baseline_effective = effective_config(baseline, args.projection == "fc1")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save(record):
        with args.output.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def call(bank, case, full=False, raw=False):
        result = up(mod.moe_gemm_a8w4, case, weights[bank])
        if raw:
            return down(mod.moe_gemm_a8w4, result, case, weights[bank], False)
        return (
            down(mod.moe_gemm_a8w4, result, case, weights[bank], True)
            if full
            else result
        )

    @contextmanager
    def configured(candidate=None):
        lookup = candidate_lookup(stock_config, candidate, args.projection)
        if args.projection == "fc2":
            from ow_bench.fc2_tile_audit import (
                LaunchAudit as FC2Audit,
                expected_configs,
            )

            down_cfg = effective_config(lookup(672, 2880, 1536, rd), False)
            effective = expected_configs(effective_config(baseline_up, True), down_cfg)
            audit = FC2Audit(kernel, effective)
            with patch.object(mod, "get_kernel_config_gluon", lookup), patch.object(
                mod, "_moe_gemm_a8w4_decode_gluon", audit
            ), patch.object(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True), patch.object(
                mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True
            ):
                yield effective, audit
            return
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
                + ([call(bank, case, raw=True)] if args.projection == "fc2" else [])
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
                    if args.projection == "fc2":
                        assert_exact(
                            call(bank, case, raw=True), stock[pattern][bank][2]
                        )
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            replay = [
                                call(bank, case, False),
                                call(bank, case, True),
                                call(bank, case, raw=True),
                            ]
                        saved = case[0].clone()
                        for changed in (False, True):
                            if changed:
                                case[0].copy_(saved.float().mul(0.5).to(saved.dtype))
                            with configured():
                                expected = [
                                    call(bank, case, False),
                                    call(bank, case, True),
                                    call(bank, case, raw=True),
                                ]
                            for out in replay:
                                out.view(torch.uint8).fill_(0x7F)
                            graph.replay()
                            torch.cuda.synchronize()
                            for actual, reference in zip(replay, expected):
                                assert_exact(actual, reference)
                        case[0].copy_(saved)
                        graph.reset()
            save(
                dict(
                    brief="v1 + Amendment 1",
                    kind="correctness",
                    candidate=candidate,
                    effective_config=effective,
                    launch_audit=audit.summary(),
                    status="pass",
                    patterns=list(cases),
                    banks=args.pool,
                    intermediate_final_exact=True,
                    **(
                        dict(
                            graph_cases=args.pool * len(cases),
                            graph_replays=args.pool * len(cases) * 2,
                            poisoned_graph_exact=True,
                            changed_activation_graph_exact=True,
                            raw_fc2_exact=True,
                        )
                        if args.projection == "fc2"
                        else {}
                    ),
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
                name = f"r{round_id}_{pattern}_{args.projection}_n{candidate['block_n']}k{candidate['block_k']}b{candidate['num_buffers']}w{candidate['num_warps']}r{candidate['row_tile_factor']}s{int(candidate.get('sparse_row_wmma', False))}e{int(candidate.get('sparse_row_epilogue', False))}"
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
                        projection=args.projection,
                        work_proxy=work_proxy(
                            histograms[pattern], candidate, args.projection
                        ),
                        baseline_work_proxy=work_proxy(
                            histograms[pattern],
                            dict(
                                block_n=baseline_effective["block_n"],
                                block_k=baseline_effective["block_k"],
                                row_tile_factor=baseline_effective["row_tile_factor"],
                            ),
                            args.projection,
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
