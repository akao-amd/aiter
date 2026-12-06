# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Full-shape exact eager and live poisoned replay gates for FC1 NB3/2/1."""

import argparse
import importlib
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ow_bench import sparse_fc1_buffers_common as gate
from ow_bench import routing_histogram_replay as measured


def measured_gate(front, moe, route):
    observations, dataset_sha = measured.dataset()
    banks = [gate.weights(seed) for seed in (151, 152)]
    changed_banks = [gate.weights(seed) for seed in (251, 252)]
    originals = [
        {k: v.clone() for k, v in kw.items() if isinstance(v, torch.Tensor)}
        for _, kw in banks
    ]
    routers = [
        measured.logits(r, dtype=torch.bfloat16, device="cuda") for r in observations
    ]
    gen = torch.Generator(device="cuda").manual_seed(6301)
    original_hidden = (
        torch.randn((168, 2880), dtype=torch.float32, device="cuda", generator=gen)
        * 0.1
    ).bfloat16()
    hidden = original_hidden.clone()
    router = routers[0].clone()
    a13 = torch.tensor(0.0073, dtype=torch.float32, device="cuda")
    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
    cases, witnesses = [], []
    with gate.b12_config(front, moe, route):
        for index, observation in enumerate(observations):
            bank = index % 2
            kwargs, changed = banks[bank][1], changed_banks[bank][1]
            for buffers in (3, 2, 1):
                hidden.copy_(original_hidden)
                router.copy_(routers[index])
                a13.fill_(0.0073)
                a2.fill_(0.125)
                for key, value in originals[bank].items():
                    kwargs[key].copy_(value)
                identity = dict(
                    observation_index=index,
                    sample=observation["sample"],
                    layer=observation["layer"],
                    bank=bank,
                    tested_buffers=buffers,
                )

                def call(selected):
                    outputs, audit = gate.call_stages(
                        front, moe, route, hidden, router, a13, a2, kwargs, selected
                    )
                    witnesses.append(
                        identity | dict(selected_buffers=selected, **audit)
                    )
                    return outputs

                candidate, reference = call(buffers), call(3)
                gate.compare(candidate, reference)
                measured.check_counts(candidate[6], observation)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replay = call(buffers)
                try:
                    for changed_input in (False, True):
                        expected_observation = observation
                        if changed_input:
                            hidden.mul_(0.5)
                            next_index = (index + 1) % len(observations)
                            router.copy_(routers[next_index])
                            expected_observation = observations[next_index]
                            a13.fill_(0.0137)
                            a2.fill_(0.3)
                            for key, value in changed.items():
                                if isinstance(value, torch.Tensor):
                                    kwargs[key].copy_(value)
                        expected = call(3)
                        gate.poison(replay)
                        for _ in range(3):
                            graph.replay()
                        torch.cuda.synchronize()
                        gate.compare(replay, expected)
                        measured.check_counts(replay[6], expected_observation)
                finally:
                    graph.reset()
                cases.append(
                    identity
                    | dict(
                        status="pass",
                        exact_stages=16,
                        original_and_changed_observed_counts_exact=True,
                        live_input_router_weight_scale_bias_poisoned_graph_exact=True,
                    )
                )
    assert len(cases) == 2160 and len(witnesses) == 10800
    return cases, witnesses, dataset_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), "Preserve prior evidence"
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe

    assert get_arch() == "gfx1250"
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    records, witnesses = [], []
    with gate.b12_config(front, moe, route):
        for seed in (51, 52):
            prepared, kwargs = gate.weights(seed)
            replacement, changed_kwargs = gate.weights(seed + 100)
            original = {
                k: v.clone() for k, v in kwargs.items() if isinstance(v, torch.Tensor)
            }
            gen = torch.Generator(device="cuda").manual_seed(13063 + seed)
            for fused, pattern, profile, buffers in itertools.product(
                (False, True),
                ("random", "uniform", "tied", "skewed", "concentrated"),
                ((torch.float32, 256), (torch.bfloat16, 128)),
                (3, 2, 1),
            ):
                dtype, stride = profile
                with patch.object(front, "_FUSED_GATHER_QUANT", fused):
                    for key, value in original.items():
                        kwargs[key].copy_(value)
                    hidden = (
                        torch.randn(
                            (168, 2880),
                            dtype=torch.float32,
                            device="cuda",
                            generator=gen,
                        )
                        * 0.1
                    ).bfloat16()
                    hidden[0, 0] = -0.0
                    router = torch.empty_strided(
                        (168, 128), (stride, 1), dtype=dtype, device="cuda"
                    )
                    router.copy_(gate.logits(pattern, gen).to(dtype))
                    a13 = torch.tensor(0.0073, dtype=torch.float32, device="cuda")
                    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
                    identity = dict(
                        seed=seed,
                        pattern=pattern,
                        logits_dtype=str(dtype),
                        rowstride=stride,
                        fused_gather=fused,
                        tested_buffers=buffers,
                    )

                    def call(selected):
                        outputs, audit = gate.call_stages(
                            front, moe, route, hidden, router, a13, a2, kwargs, selected
                        )
                        witnesses.append(
                            identity | dict(selected_buffers=selected, **audit)
                        )
                        return outputs

                    gate.compare(call(buffers), call(3))
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        replay = call(buffers)
                    try:
                        for changed in (False, True):
                            if changed:
                                hidden.mul_(0.5)
                                router.copy_(
                                    gate.logits(
                                        "skewed" if pattern == "random" else "random",
                                        gen,
                                    ).to(dtype)
                                )
                                a13.fill_(0.0137)
                                a2.fill_(0.3)
                                for key, value in changed_kwargs.items():
                                    if isinstance(value, torch.Tensor):
                                        kwargs[key].copy_(value)
                            expected = call(3)
                            gate.poison(replay)
                            for _ in range(3):
                                graph.replay()
                            torch.cuda.synchronize()
                            gate.compare(replay, expected)
                    finally:
                        graph.reset()
                    records.append(
                        identity
                        | dict(
                            status="pass",
                            exact_stages=16,
                            live_input_router_weight_scale_bias_poisoned_graph_exact=True,
                        )
                    )
            del prepared, replacement, original
    assert len(records) == 120 and len(witnesses) == 600
    measured_cases, measured_witnesses, dataset_sha = measured_gate(front, moe, route)
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=records,
        stages=list(gate.STAGES),
        witnesses=witnesses,
        served_histogram_cases=measured_cases,
        served_histogram_witnesses=measured_witnesses,
        histogram_dataset_sha256=dataset_sha,
        reference="Actual B12 loader/Quark/frontend with FC1 NB3; both gather paths, sparse/packed/zero-tail FC1 and FC2 weight K1440",
        scope="Benchmark-only config getter patch: paired FC1 NB3/2/1; no production selector/config change",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            dict(
                status="pass",
                cases=len(records) + len(measured_cases),
                witnesses=len(witnesses) + len(measured_witnesses),
                histogram_cases=len(measured_cases),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
