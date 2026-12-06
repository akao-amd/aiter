# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Full-shape FC2 separate N-tail launches with both B14 FC1 features retained gates against the independent B14 reference."""

import argparse
import importlib
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ow_bench import fc2_streamed_pair_x_common as gate
from ow_bench import routing_histogram_replay as measured
from ow_bench.fc2_separate_tail_reference import call as candidate_call
from ow_bench.fc2_streamed_pair_x_reference import reference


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
    with gate.b14_config(front, moe, route):
        for index, observation in enumerate(observations):
            bank = index % 2
            kwargs, changed = banks[bank][1], changed_banks[bank][1]
            for enabled in (False, True):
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
                    tested_separate_tail=enabled,
                )

                def call(selected, *, original=False):
                    outputs, audit = candidate_call(
                        front,
                        moe,
                        route,
                        hidden,
                        router,
                        a13,
                        a2,
                        kwargs,
                        selected,
                        original=original,
                    )
                    witnesses.append(
                        identity
                        | dict(
                            selected_separate_tail=selected,
                            original_reference_path=original,
                            **audit
                        )
                    )
                    return outputs

                candidate, reference = call(enabled), call(False, original=True)
                gate.compare(candidate, reference)
                measured.check_counts(candidate[6], observation)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replay = call(enabled)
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
                        expected = call(False, original=True)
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
    assert len(cases) == 1440 and len(witnesses) == 7200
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
    reference()
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    records, witnesses = [], []
    with gate.b14_config(front, moe, route):
        for seed in (51, 52):
            prepared, kwargs = gate.weights(seed)
            replacement, changed_kwargs = gate.weights(seed + 100)
            original = {
                k: v.clone() for k, v in kwargs.items() if isinstance(v, torch.Tensor)
            }
            gen = torch.Generator(device="cuda").manual_seed(13063 + seed)
            for fused, pattern, profile, enabled in itertools.product(
                (False, True),
                ("random", "uniform", "tied", "skewed", "concentrated"),
                ((torch.float32, 256), (torch.bfloat16, 128)),
                (False, True),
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
                        tested_separate_tail=enabled,
                    )

                    def call(selected, *, original=False):
                        outputs, audit = candidate_call(
                            front,
                            moe,
                            route,
                            hidden,
                            router,
                            a13,
                            a2,
                            kwargs,
                            selected,
                            original=original,
                        )
                        witnesses.append(
                            identity
                            | dict(
                                selected_separate_tail=selected,
                                original_reference_path=original,
                                **audit
                            )
                        )
                        return outputs

                    gate.compare(call(enabled), call(False, original=True))
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        replay = call(enabled)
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
                            expected = call(False, original=True)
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
    assert len(records) == 80 and len(witnesses) == 400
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
        reference="Independent frozen B14 public wrapper/shader/config, promoted frontend and FC1 NB3",
        reference_manifest=reference()[1],
        scope="Public-wrapper FC2 separate N-tail launches with both B14 FC1 features retained disabled/enabled versus independent B14; FC1 sparse/packed/zero-tail retained",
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
