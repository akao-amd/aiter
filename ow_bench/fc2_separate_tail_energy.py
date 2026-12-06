# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""FC2 separate N-tail launches with both B14 FC1 features retained gross-energy replay with eight disabled-candidate controls."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import random
import statistics
import time

import torch

from ow_bench import fc2_streamed_pair_x_common as gate
from ow_bench import routing_histogram_replay as measured
from ow_bench.fc2_separate_tail_reference import call as candidate_call
from ow_bench.fc2_streamed_pair_x_reference import reference
from ow_bench.power_sample import PowerSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power-output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists() and not args.power_output.exists()
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe

    assert get_arch() == "gfx1250"
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    reference()
    patterns = ("random", "skewed", "concentrated", "served")
    observations, dataset_sha = measured.dataset()
    counts_sha = hashlib.sha256(
        json.dumps([r["counts"] for r in observations], separators=(",", ":")).encode()
    ).hexdigest()
    banks = [gate.weights(51 + i) for i in range(4)]
    gen = torch.Generator(device="cuda").manual_seed(13061)
    hidden = (
        torch.randn((168, 2880), dtype=torch.float32, device="cuda", generator=gen)
        * 0.1
    ).bfloat16()
    routers = {p: gate.logits(p, gen).bfloat16() for p in patterns if p != "served"}
    served_routers = [
        measured.logits(r, dtype=torch.bfloat16, device="cuda") for r in observations
    ]
    a13 = torch.tensor(0.0073, dtype=torch.float32, device="cuda")
    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save(row):
        row.update(
            brief="v1 + Amendment1",
            reference_fused_gather_quant=True,
            reference_kernel_gather=False,
            reference_manifest=reference()[1],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            histogram_dataset_sha256=dataset_sha,
        )
        with args.output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def call(pattern, context, enabled, *, original=False):
        bank = context % 4
        router = served_routers[context] if pattern == "served" else routers[pattern]
        stages, audit = candidate_call(
            front,
            moe,
            route,
            hidden,
            router,
            a13,
            a2,
            banks[bank][1],
            enabled,
            original=original,
        )
        if pattern == "served":
            observation = observations[context]
            audit.update(
                observation_index=context,
                sample=observation["sample"],
                layer=observation["layer"],
                bank=bank,
            )
        return stages[-1], audit, stages[6] if pattern == "served" else None

    with gate.b14_config(front, moe, route):

        def contexts(pattern):
            return 720 if pattern == "served" else 32

        def verify_counts(pattern, captured):
            if pattern == "served":
                assert len(captured) == 720
                for index, (_, _, histogram) in enumerate(captured):
                    measured.check_counts(histogram, observations[index])

        stock = {}
        for pattern in patterns:
            captured = [
                call(pattern, i, False, original=True)
                for i in range(720 if pattern == "served" else 4)
            ]
            verify_counts(pattern, captured)
            stock[pattern] = [result for result, _, _ in captured]
        del captured
        for enabled in (False, True):
            audits, histogram_audits = [], []
            for pattern in patterns:
                captured = [
                    call(pattern, index, enabled)
                    for index in range(720 if pattern == "served" else 4)
                ]
                verify_counts(pattern, captured)
                for index, (result, audit, _) in enumerate(captured):
                    gate.exact(result, stock[pattern][index])
                    (histogram_audits if pattern == "served" else audits).append(audit)
            del captured
            save(
                dict(
                    kind="correctness",
                    status="pass",
                    separate_tail=enabled,
                    patterns=list(patterns),
                    banks=4,
                    final_exact=True,
                    audits=audits,
                    served_histogram_audits=histogram_audits,
                    observed_counts=[r["counts"] for r in observations],
                    observed_counts_sha256=counts_sha,
                    observed_counts_exact=True,
                )
            )

        def measure(pattern, enabled, phase, *, original=False):
            for bank in range(4):
                call(pattern, bank, enabled, original=original)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            audits = []
            with torch.cuda.graph(graph):
                captured = [
                    call(pattern, i, enabled, original=original)
                    for i in range(contexts(pattern))
                ]
            outputs = [result for result, _, _ in captured]
            audits.extend(audit for _, audit, _ in captured)
            calls_per_sample = contexts(pattern) * 8
            try:
                gate.poison(
                    outputs + [hist for _, _, hist in captured if hist is not None]
                )
                graph.replay()
                torch.cuda.synchronize()
                for i, result in enumerate(outputs):
                    gate.exact(
                        result, stock[pattern][i if pattern == "served" else i % 4]
                    )
                verify_counts(pattern, captured)
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                begin = time.time()
                deadline = time.monotonic() + 8
                save(
                    dict(
                        kind="phase_start",
                        phase=phase,
                        epoch_s=begin,
                        separate_tail=enabled,
                    )
                )
                samples, gpu_ms, completed_calls = [], 0.0, 0
                while time.monotonic() < deadline:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(8):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    elapsed = start.elapsed_time(end)
                    samples.append(elapsed * 1000 / calls_per_sample)
                    gpu_ms += elapsed
                    completed_calls += calls_per_sample
                finish = time.time()
                save(
                    dict(
                        kind="phase_end",
                        phase=phase,
                        epoch_s=finish,
                        begin_epoch_s=begin,
                        separate_tail=enabled,
                    )
                )
                for i, result in enumerate(outputs):
                    gate.exact(
                        result, stock[pattern][i if pattern == "served" else i % 4]
                    )
                verify_counts(pattern, captured)
            finally:
                graph.reset()
            assert (
                type(completed_calls) is int
                and completed_calls == len(samples) * calls_per_sample
            )
            assert (
                gpu_ms == sum(samples) * calls_per_sample / 1000
                or abs(gpu_ms - sum(samples) * calls_per_sample / 1000) < 1e-8
            )
            return dict(
                phase=phase,
                separate_tail=enabled,
                original_reference_path=original,
                median_us=statistics.median(samples),
                samples_us=samples,
                gpu_ms=gpu_ms,
                calls=completed_calls,
                logical_moe_calls=completed_calls,
                physical_fc2_launches=completed_calls * (1 + int(enabled)),
                physical_total_gemm_launches=completed_calls * (2 + int(enabled)),
                calls_per_sample=calls_per_sample,
                captured_calls=contexts(pattern),
                served_histogram_replay=pattern == "served",
                observed_counts_exact=pattern == "served",
                observed_counts_sha256=counts_sha if pattern == "served" else None,
                observed_count_checks=1440 if pattern == "served" else 0,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                start_epoch_s=begin,
                end_epoch_s=finish,
                poisoned_graph_exact=True,
                audits=audits,
            )

        schedule = [
            (pattern, enabled) for pattern in patterns for enabled in (False, True)
        ]
        rng = random.Random(1205)
        with PowerSampler(args.power_output):
            for round_id in range(2):
                rng.shuffle(schedule)
                for pattern, enabled in schedule:
                    phase = f"r{round_id}_{pattern}_m{int(enabled)}"
                    a1 = measure(pattern, False, phase + "_A1", original=True)
                    b = measure(pattern, enabled, phase + "_B")
                    a2_arm = measure(pattern, False, phase + "_A2", original=True)
                    save(
                        dict(
                            kind="energy_pair",
                            round=round_id,
                            pattern=pattern,
                            separate_tail=enabled,
                            a1=a1,
                            b=b,
                            a2=a2_arm,
                            disabled_candidate_control=not enabled,
                        )
                    )


if __name__ == "__main__":
    main()
