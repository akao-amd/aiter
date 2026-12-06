# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Exclusive full-frontend gross-energy screen with six stock-as-B controls."""

import argparse
from contextlib import ExitStack
import hashlib
import importlib
import json
from pathlib import Path
import random
import statistics
import time
from unittest.mock import patch

import torch

from ow_bench import fc2_combined_weight_scales_serving as gate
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
    kernel = moe._moe_gemm_a8w4_decode_gluon
    _, original_gemm, quant = front._import_aiter_w4a8()
    patterns = ("random", "skewed", "concentrated")
    banks = [gate.weights(51 + i) for i in range(4)]
    payloads = [
        moe.pack_moe_fc2_weight_scales(kw["w2_weight"], kw["w2_weight_scale"])
        for _, kw in banks
    ]
    gen = torch.Generator(device="cuda").manual_seed(13061)
    hidden = (
        torch.randn((168, 2880), dtype=torch.float32, device="cuda", generator=gen)
        * 0.1
    ).bfloat16()
    routers = {p: gate.logits(p, gen).bfloat16() for p in patterns}
    a13 = torch.tensor(0.0073, dtype=torch.float32, device="cuda")
    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save(row):
        row.update(
            brief="v1 + Amendment1",
            reference_fused_gather_quant=True,
            reference_kernel_gather=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        with args.output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def call(pattern, bank, enabled):
        payload = payloads[bank]
        audit = gate.LaunchAudit(kernel, enabled, payload)

        def gemm(*pos, **kw):
            if not kw.get("apply_swiglu"):
                assert kw["zero_padded_K"] == 1440
                kw["combined_weight_scales"] = payload
            else:
                assert kw["zero_padded_N"] == 2880
            return original_gemm(*pos, **kw)

        with ExitStack() as stack:
            for obj, name, value in (
                (moe, "_GPT_OSS_FC2_COMBINED_WEIGHT_SCALES", enabled),
                (moe, "_moe_gemm_a8w4_decode_gluon", audit),
                (front, "_import_aiter_w4a8", lambda: (route, gemm, quant)),
            ):
                stack.enter_context(patch.object(obj, name, value))
            output = front.aiter_w4a8_gfx1250_forward(
                hidden,
                routers[pattern],
                4,
                a13_scale=a13,
                a2_scale=a2,
                gemm1_alpha=1.702,
                gemm1_limit=7.0,
                **banks[bank][1],
            )
        assert len(audit.fc1_inputs) == len(audit.raw_fc2) == 1
        return output, audit.summary()

    with gate.b12_config(front, moe, route):
        stock = {p: [call(p, i, False)[0] for i in range(4)] for p in patterns}
        for enabled in (False, True):
            audits = []
            for pattern in patterns:
                for bank in range(4):
                    result, audit = call(pattern, bank, enabled)
                    gate.exact(result, stock[pattern][bank])
                    audits.append(audit)
            save(
                dict(
                    kind="correctness",
                    status="pass",
                    combined_weight_scales=enabled,
                    patterns=list(patterns),
                    banks=4,
                    final_exact=True,
                    audits=audits,
                )
            )

        def measure(pattern, enabled, phase):
            for bank in range(4):
                call(pattern, bank, enabled)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            audits = []
            with torch.cuda.graph(graph):
                captured = [call(pattern, i % 4, enabled) for i in range(32)]
            outputs = [result for result, audit in captured]
            audits.extend(audit for result, audit in captured)
            try:
                gate.poison(outputs)
                graph.replay()
                torch.cuda.synchronize()
                for i, result in enumerate(outputs):
                    gate.exact(result, stock[pattern][i % 4])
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
                        combined_weight_scales=enabled,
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
                    samples.append(elapsed * 1000 / 256)
                    gpu_ms += elapsed
                    completed_calls += 256
                finish = time.time()
                save(
                    dict(
                        kind="phase_end",
                        phase=phase,
                        epoch_s=finish,
                        begin_epoch_s=begin,
                        combined_weight_scales=enabled,
                    )
                )
                for i, result in enumerate(outputs):
                    gate.exact(result, stock[pattern][i % 4])
            finally:
                graph.reset()
            assert (
                type(completed_calls) is int and completed_calls == len(samples) * 256
            )
            assert (
                gpu_ms == sum(samples) * 256 / 1000
                or abs(gpu_ms - sum(samples) * 256 / 1000) < 1e-8
            )
            return dict(
                phase=phase,
                combined_weight_scales=enabled,
                median_us=statistics.median(samples),
                samples_us=samples,
                gpu_ms=gpu_ms,
                calls=completed_calls,
                calls_per_sample=256,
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
                    a1 = measure(pattern, False, phase + "_A1")
                    b = measure(pattern, enabled, phase + "_B")
                    a2_arm = measure(pattern, False, phase + "_A2")
                    save(
                        dict(
                            kind="energy_pair",
                            round=round_id,
                            pattern=pattern,
                            combined_weight_scales=enabled,
                            a1=a1,
                            b=b,
                            a2=a2_arm,
                            stock_as_b=not enabled,
                        )
                    )


if __name__ == "__main__":
    main()
