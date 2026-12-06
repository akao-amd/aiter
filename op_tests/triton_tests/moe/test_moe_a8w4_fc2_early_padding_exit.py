# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""FC2 early padding exit through the public wrapper and frozen B13 frontend."""

import importlib

import pytest
import torch


@pytest.fixture(scope="module")
def bank():
    from ow_bench.fc2_early_padding_exit_common import weights

    return weights(651)


@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("fused", (False, True))
@pytest.mark.parametrize(
    "pattern", ("random", "uniform", "tied", "skewed", "concentrated")
)
def test_exact_stages_and_poisoned_graph(monkeypatch, bank, enabled, fused, pattern):
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from ow_bench import fc2_early_padding_exit_common as gate
    from ow_bench.fc2_early_padding_exit_reference import call

    if get_arch() != "gfx1250":
        pytest.skip("FC2 early padding exit requires gfx1250")
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(front, "_FUSED_GATHER_QUANT", fused)
    gen = torch.Generator(device="cuda").manual_seed(6501)
    hidden = (
        torch.randn((168, 2880), dtype=torch.float32, device="cuda", generator=gen)
        * 0.1
    ).bfloat16()
    router = gate.logits(pattern, gen).bfloat16()
    a13 = torch.tensor(0.0073, dtype=torch.float32, device="cuda")
    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
    kwargs = bank[1]

    def run(mode, original=False):
        stages, audit = call(
            front,
            moe,
            route,
            hidden,
            router,
            a13,
            a2,
            kwargs,
            mode,
            original=original,
        )
        assert audit["fc1_launches"] == audit["fc2_launches"] == 1
        assert audit["weight_n_2880_launches"] == 1
        assert audit["row8_fc1_launches"] == 1
        assert audit["zero_weight_k_1440_launches"] == 1
        assert audit["early_padding_fc2_launches"] == int(mode)
        return stages

    gate.compare(run(enabled), run(False, original=True))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run(enabled)
    try:
        hidden.mul_(0.5)
        router.copy_(
            gate.logits("random" if pattern != "random" else "skewed", gen).bfloat16()
        )
        a13.fill_(0.0137)
        a2.fill_(0.3)
        expected = run(False, original=True)
        gate.poison(outputs)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        gate.compare(outputs, expected)
    finally:
        graph.reset()


def make_bench_inputs(seed=651, pattern="random"):
    from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import make_inputs
    from ow_bench.fc2_early_padding_exit_common import weights

    _, scale, rd, _ = make_inputs(168, pattern)
    _, kwargs = weights(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1000)
    x = (
        torch.randn((672, 1536), dtype=torch.float32, device="cuda", generator=gen)
        * 0.1
    ).to(torch.float8_e4m3fn)
    x[:, 1440:] = 0
    return (
        x,
        kwargs["w2_weight"],
        kwargs["w2_weight_scale"],
        scale,
        kwargs["w2_weight_bias"],
        rd,
    )
