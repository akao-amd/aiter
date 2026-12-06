# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Recovered full-frontend gross joules for group counts versus stockW8."""

import argparse
from contextlib import contextmanager
import importlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import time
from unittest.mock import patch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power-output", type=Path, required=True)
    parser.add_argument("--bitmap-counts", action="store_true")
    parser.add_argument("--group8-reductions", action="store_true")
    parser.add_argument("--describe", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    assert not args.group8_reductions or args.bitmap_counts
    requested_modes = [0, 8] if args.group8_reductions else [0, 8, 32]
    if args.describe:
        print(
            json.dumps(
                dict(
                    brief="v1 + Amendment1",
                    modes=requested_modes,
                    bitmap_group_counts=args.bitmap_counts,
                    group8_reductions=args.group8_reductions,
                    patterns=["random", "skewed", "concentrated"],
                    pool=4,
                    calls=32,
                    triples=len(requested_modes) * 6,
                    phases=len(requested_modes) * 18,
                    seconds=8,
                    operation="full_frontend",
                    exclusive="gpus: 1x",
                    reference_fused_gather_quant=True,
                    reference_kernel_gather=False,
                    reference_topk_warps=8,
                    logits_dtype="torch.bfloat16",
                )
            )
        )
        return
    for path in (args.output, args.power_output):
        assert not path.exists(), "Preserve prior evidence: " + str(path)
    import torch
    import triton
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from ow_bench.power_sample import PowerSampler
    from ow_bench.routing_group_counts_audit import (
        RoutingGroupCountsAudit,
        TopLaunch,
        SortLaunch,
        MoEAudit,
    )
    from op_tests.triton_tests.moe.moe_routing.test_routing_decode import tensors

    assert get_arch() == "gfx1250"
    spec = importlib.util.spec_from_file_location(
        "codexB_routing_group_counts_gate",
        args.sglang_root / "ow_bench/routing_group_counts_serving.py",
    )
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    top = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    moe = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    gemm_kernel, top_kernel = moe._moe_gemm_a8w4_decode_gluon, top._topk
    grouped_sort = importlib.import_module(
        "aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_routing.routing"
    )
    stock_sort_kernel, grouped_sort_kernel = (
        route._combined_routing_decode,
        grouped_sort._combined_routing_decode_group_counts,
    )
    dtype_witness = gate.router_dtype_witness()
    assert dtype_witness["logits_dtype"] == "torch.bfloat16"
    original_routing, original_preprocess = route.routing, front._gather_pad_static_fp8
    patterns, modes, pool, calls = (
        ["random", "skewed", "concentrated"],
        requested_modes,
        4,
        32,
    )
    banks = [gate.weights(51 + i) for i in range(pool)]
    cases = {}
    for pattern in patterns:
        cases[pattern] = []
        for bank in range(pool):
            gen = torch.Generator(device="cuda").manual_seed(13056 + bank)
            hidden = (
                torch.randn(
                    (168, 2880), dtype=torch.float32, device="cuda", generator=gen
                )
                * 0.1
            ).bfloat16()
            cases[pattern].append((hidden, gate.logits(pattern, gen).bfloat16()))
    a13 = torch.tensor(0.03125, dtype=torch.float32, device="cuda")
    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
    captured_routing = []

    def collect_routing(*pos, **kw):
        result = original_routing(*pos, **kw)
        captured_routing.append(result)
        return result

    def call(pattern, bank):
        hidden, router = cases[pattern][bank]
        captured_routing.clear()
        output = front.aiter_w4a8_gfx1250_forward(
            hidden,
            router,
            4,
            a13_scale=a13,
            a2_scale=a2,
            gemm1_alpha=1.702,
            gemm1_limit=7.0,
            **banks[bank][1],
        )
        assert len(captured_routing) == 1
        return (*tensors(captured_routing[0]), output)

    def exact(actual, expected):
        assert len(actual) == len(expected) == 10
        for a, b in zip(actual, expected, strict=True):
            gate.exact(a.contiguous(), b.contiguous())

    @contextmanager
    def configured(mode):
        assert type(mode) is int and mode in modes
        ga, ta, preprocess_calls = (
            MoEAudit(gemm_kernel),
            RoutingGroupCountsAudit(
                top_kernel,
                stock_sort_kernel,
                grouped_sort_kernel,
                mode,
                bitmap=args.bitmap_counts,
                reductions=args.group8_reductions,
            ),
            [],
        )

        def preprocess(*pos, **kw):
            assert pos[0].shape == (168, 2880) and pos[0].dtype == torch.bfloat16
            assert kw.get("prequantized", False) is False
            assert pos[1].shape == (672,) and pos[2] == 4 and pos[4] == 2944
            preprocess_calls.append(True)
            return original_preprocess(*pos, **kw)

        def summary():
            assert (
                ta.topk_calls
                == ta.sort_calls
                == ga.fc1_launches
                == ga.fc2_launches
                == len(preprocess_calls)
            )
            return dict(
                routing_audit=ta.summary(),
                gemm_audit=ga.summary(),
                preprocess_calls=len(preprocess_calls),
            )

        with patch.object(
            top, "_BITMAP_GROUP_COUNTS", args.bitmap_counts
        ), patch.object(
            top, "_GROUPED_TOP4_REDUCTIONS", args.group8_reductions
        ), patch.object(
            front, "_ROUTING_GROUP_COUNTS", mode
        ), patch.object(
            moe, "_moe_gemm_a8w4_decode_gluon", ga
        ), patch.object(
            top, "_topk", TopLaunch(ta)
        ), patch.object(
            route, "_combined_routing_decode", SortLaunch(ta, False)
        ), patch.object(
            grouped_sort, "_combined_routing_decode_group_counts", SortLaunch(ta, True)
        ), patch.object(
            front, "_gather_pad_static_fp8", preprocess
        ):
            yield summary, ta

    def save(row):
        assert front._FUSED_GATHER_QUANT is True and front._KERNEL_GATHER is False
        row.update(
            reference_fused_gather_quant=True,
            reference_kernel_gather=False,
            bitmap_group_counts=args.bitmap_counts
            and bool(row.get("routing_group_counts", 0)),
            group8_reductions=args.group8_reductions
            and row.get("routing_group_counts", 0) == 8,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    with gate.b12_config(front, moe, route), patch.object(
        route, "routing", collect_routing
    ):
        with configured(0):
            stock = {
                pattern: [call(pattern, bank) for bank in range(pool)]
                for pattern in patterns
            }
        packed_references = {
            (pattern, mode): [
                gate.expected_counts(result[8], mode) for result in stock[pattern]
            ]
            for pattern in patterns
            for mode in (8, 32)
        }
        histograms = {
            pattern: [list(result[1].tolist()) for result in stock[pattern]]
            for pattern in patterns
        }
        for mode in modes:
            with configured(mode) as (audit, routing_audit):
                for pattern in patterns:
                    for bank in range(pool):
                        exact(call(pattern, bank), stock[pattern][bank])
                if mode:
                    assert len(routing_audit.count_buffers) == len(patterns) * pool
                    for count, expected in zip(
                        routing_audit.count_buffers,
                        [
                            c
                            for pattern in patterns
                            for c in packed_references[pattern, mode]
                        ],
                        strict=True,
                    ):
                        gate.exact(count, expected)
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="correctness",
                        status="pass",
                        routing_group_counts=mode,
                        patterns=patterns,
                        banks=pool,
                        routing_and_final_exact=True,
                        packed_counts_exact=True,
                        **audit(),
                    )
                )

        def capture(pattern, mode, routing_audit):
            for bank in range(pool):
                call(pattern, bank)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = [call(pattern, i % pool) for i in range(calls)]
            for result in outputs:
                gate.poison(result)
            count_buffers = routing_audit.count_buffers[-calls:] if mode else []
            assert len(count_buffers) == (calls if mode else 0)
            gate.poison(count_buffers)
            graph.replay()
            torch.cuda.synchronize()
            for i, result in enumerate(outputs):
                exact(result, stock[pattern][i % pool])
            for i, count in enumerate(count_buffers):
                gate.exact(count, packed_references[pattern, mode][i % pool])
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            return graph, outputs, count_buffers

        def measure(pattern, mode, phase):
            with configured(mode) as (audit, routing_audit):
                graph, outputs, count_buffers = capture(pattern, mode, routing_audit)
                begin = time.time()
                deadline = time.monotonic() + 8
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="phase_start",
                        phase=phase,
                        epoch_s=begin,
                        routing_group_counts=mode,
                        group8_reductions=args.group8_reductions and mode == 8,
                    )
                )
                samples, gpu_ms, completed_calls = [], 0.0, 0
                while time.monotonic() < deadline:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    start.record()
                    for _ in range(8):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    elapsed = start.elapsed_time(end)
                    gpu_ms += elapsed
                    completed_calls += 256
                    samples.append(elapsed * 1000 / 256)
                finish = time.time()
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="phase_end",
                        phase=phase,
                        epoch_s=finish,
                        begin_epoch_s=begin,
                        routing_group_counts=mode,
                        group8_reductions=args.group8_reductions and mode == 8,
                    )
                )
                for i, result in enumerate(outputs):
                    exact(result, stock[pattern][i % pool])
                for i, count_buffer in enumerate(count_buffers):
                    gate.exact(count_buffer, packed_references[pattern, mode][i % pool])
                graph.reset()
                assert (
                    type(completed_calls) is int
                    and completed_calls == len(samples) * 256
                )
                return dict(
                    median_us=statistics.median(samples),
                    samples_us=samples,
                    start_epoch_s=begin,
                    end_epoch_s=finish,
                    gpu_ms=gpu_ms,
                    calls_per_sample=256,
                    count_replay_poisoned=True,
                    calls=completed_calls,
                    routing_group_counts=mode,
                    bitmap_group_counts=args.bitmap_counts and bool(mode),
                    group8_reductions=args.group8_reductions and mode == 8,
                    reference_fused_gather_quant=True,
                    reference_kernel_gather=False,
                    **audit(),
                )

        schedule = [(pattern, mode) for pattern in patterns for mode in modes]
        rng = random.Random(1205)
        with PowerSampler(args.power_output):
            for round_id in range(2):
                rng.shuffle(schedule)
                for pattern, mode in schedule:
                    name = f"r{round_id}_{pattern}_m{mode}"
                    a1 = measure(pattern, 0, name + "_A1")
                    b = measure(pattern, mode, name + "_B")
                    a2_result = measure(pattern, 0, name + "_A2")
                    save(
                        dict(
                            brief="v1 + Amendment1",
                            kind="energy_timing",
                            status="pass",
                            round=round_id,
                            pattern=pattern,
                            routing_group_counts=mode,
                            batch=168,
                            pool=pool,
                            operation="full_frontend",
                            logits_dtype="torch.bfloat16",
                            router_dtype_witness=dtype_witness,
                            routing_histograms=histograms[pattern],
                            a_before=a1,
                            b_fused=b,
                            a_after=a2_result,
                            torch=torch.__version__,
                            triton=triton.__version__,
                            note="Gross full-card joules include idle; no serving claim from this screen.",
                        )
                    )


if __name__ == "__main__":
    main()
