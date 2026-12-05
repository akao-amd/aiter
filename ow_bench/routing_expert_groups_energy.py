# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Recovered full-frontend gross-J measurements for shared routing histograms."""

import argparse
from contextlib import contextmanager
import importlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import time
from unittest.mock import patch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power-output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument(
        "--patterns", nargs="+", default=["random", "skewed", "concentrated"]
    )
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    assert args.groups == [1, 2, 4, 8] and args.patterns == [
        "random",
        "skewed",
        "concentrated",
    ]
    assert args.pool == 4 and args.calls >= 16 and args.calls % args.pool == 0
    assert args.seconds >= 6 and args.rounds == 2
    return args


def main():
    args = parse_args()
    if args.describe:
        print(
            json.dumps(
                dict(
                    brief="v1 + Amendment1",
                    groups=args.groups,
                    patterns=args.patterns,
                    pool=args.pool,
                    operation="full_frontend",
                    triples=24,
                    phases=72,
                    phase_seconds=args.seconds,
                    exclusive="gpus: 1x",
                )
            )
        )
        return
    for path in (args.output, args.power_output):
        if path.exists():
            raise FileExistsError("Preserve previous evidence: " + str(path))
    import torch
    import triton

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from ow_bench.fc2_zero_weight_k_audit import LaunchAudit
    from ow_bench.power_sample import PowerSampler
    from ow_bench.routing_expert_groups_audit import RoutingAudit
    from op_tests.triton_tests.moe.moe_routing.test_routing_decode import tensors

    assert get_arch() == "gfx1250"
    spec = importlib.util.spec_from_file_location(
        "codexB_grouped_served",
        args.sglang_root / "ow_bench/routing_expert_groups_serving.py",
    )
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    routing = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    moe = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_kernel = routing._combined_routing_decode
    gemm_kernel = moe._moe_gemm_a8w4_decode_gluon
    original_routing = routing.routing
    weights = [gate.weights(51 + i) for i in range(args.pool)]
    cases = {}
    for pattern in args.patterns:
        banks = []
        for bank in range(args.pool):
            gen = torch.Generator(device="cuda").manual_seed(13051 + bank)
            hidden = (
                torch.randn(
                    (168, 2880), device="cuda", dtype=torch.float32, generator=gen
                )
                * 0.1
            ).bfloat16()
            router = gate.logits(pattern, gen)
            banks.append((hidden, router))
        cases[pattern] = banks
    a13 = torch.tensor(0.03125, dtype=torch.float32, device="cuda")
    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
    captured_routing = []

    def collect_routing(*pos, **kwargs):
        result = original_routing(*pos, **kwargs)
        captured_routing.append(result)
        return result

    def call(pattern, bank):
        hidden, router = cases[pattern][bank]
        captured_routing.clear()
        output = front.aiter_w4a8_gfx1250_forward(
            hidden_states=hidden,
            router_logits=router,
            topk=4,
            a13_scale=a13,
            a2_scale=a2,
            gemm1_alpha=1.702,
            gemm1_limit=7.0,
            **weights[bank][1],
        )
        assert len(captured_routing) == 1
        return (*tensors(captured_routing[0]), output)

    def exact(actual, expected):
        assert len(actual) == len(expected) == 10
        for a, b in zip(actual, expected):
            gate.exact(a, b)

    effective = dict(
        block_m=16,
        block_n=256,
        block_k=256,
        num_buffers=2,
        num_warps=4,
        waves_per_eu=0,
        row_tile_factor=1,
        weight_k_limit=1440,
    )

    @contextmanager
    def configured(group):
        route_audit = RoutingAudit(routing_kernel, group)
        gemm_audit = LaunchAudit(gemm_kernel, effective)
        with patch.object(
            routing, "_GPT_OSS_ROUTING_EXPERT_GROUPS", str(group)
        ), patch.object(routing, "_combined_routing_decode", route_audit), patch.object(
            moe, "_moe_gemm_a8w4_decode_gluon", gemm_audit
        ):
            yield route_audit, gemm_audit

    def save(row):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    with patch.object(routing, "is_tdm_avail", lambda: False), patch.object(
        routing, "_GPT_OSS_FUSED_ROUTING", True
    ), patch.object(routing, "_USE_HERD", False), patch.object(
        routing, "routing", collect_routing
    ), patch.object(
        moe, "_32K_MOE_UP_ROW_TILES", True
    ), patch.object(
        moe, "_GPT_OSS_SPARSE_FC1_WMMA", True
    ), patch.object(
        moe, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True
    ), patch.object(
        front, "_ZERO_PAD_FC1", True
    ), patch.object(
        front, "_ZERO_PAD_FC2_K", True
    ), patch.object(
        front, "_FUSED_GATHER_QUANT", False
    ), patch.object(
        front, "_KERNEL_GATHER", False
    ):
        with configured(1):
            stock = {
                pattern: [call(pattern, bank) for bank in range(args.pool)]
                for pattern in args.patterns
            }
        histograms = {
            pattern: [list(result[1].tolist()) for result in stock[pattern]]
            for pattern in args.patterns
        }
        for group in args.groups:
            with configured(group) as (ra, ga):
                for pattern in args.patterns:
                    for bank in range(args.pool):
                        exact(call(pattern, bank), stock[pattern][bank])
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="correctness",
                        status="pass",
                        group=group,
                        patterns=args.patterns,
                        banks=args.pool,
                        routing_and_final_exact=True,
                        routing_audit=ra.summary(),
                        gemm_audit=ga.summary(),
                    )
                )

        def capture(pattern):
            for bank in range(args.pool):
                call(pattern, bank)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = [call(pattern, i % args.pool) for i in range(args.calls)]
            for result in outputs:
                for tensor in result:
                    tensor.view(torch.uint8).fill_(0xA5)
            graph.replay()
            torch.cuda.synchronize()
            for i, result in enumerate(outputs):
                exact(result, stock[pattern][i % args.pool])
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            return graph, outputs

        def measure(pattern, group, phase):
            with configured(group) as (ra, ga):
                graph, outputs = capture(pattern)
                begin = time.time()
                deadline = time.monotonic() + args.seconds
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="phase_start",
                        phase=phase,
                        epoch_s=begin,
                        group=group,
                    )
                )
                samples = []
                gpu_ms = 0.0
                count = 0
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
                    count += 8 * args.calls
                    samples.append(elapsed * 1000 / (args.calls * 8))
                finish = time.time()
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="phase_end",
                        phase=phase,
                        epoch_s=finish,
                        begin_epoch_s=begin,
                    )
                )
                for i, result in enumerate(outputs):
                    exact(result, stock[pattern][i % args.pool])
                graph.reset()
                return dict(
                    median_us=statistics.median(samples),
                    samples_us=samples,
                    start_epoch_s=begin,
                    end_epoch_s=finish,
                    gpu_ms=gpu_ms,
                    calls=count,
                    group=group,
                    routing_audit=ra.summary(),
                    gemm_audit=ga.summary(),
                )

        schedule = [
            (pattern, group) for pattern in args.patterns for group in args.groups
        ]
        rng = random.Random(1205)
        with PowerSampler(args.power_output):
            for round_id in range(args.rounds):
                rng.shuffle(schedule)
                for pattern, group in schedule:
                    name = f"r{round_id}_{pattern}_g{group}"
                    a1 = measure(pattern, 1, name + "_A1")
                    b = measure(pattern, group, name + "_B")
                    a2_result = measure(pattern, 1, name + "_A2")
                    save(
                        dict(
                            brief="v1 + Amendment1",
                            kind="energy_timing",
                            status="pass",
                            round=round_id,
                            pattern=pattern,
                            group=group,
                            batch=168,
                            pool=args.pool,
                            operation="full_frontend",
                            routing_histograms=histograms[pattern],
                            a_before=a1,
                            b_fused=b,
                            a_after=a2_result,
                            torch=torch.__version__,
                            triton=triton.__version__,
                            note="Gross full-card joules include idle; no serving claim from this kernel screen.",
                        )
                    )


if __name__ == "__main__":
    main()
