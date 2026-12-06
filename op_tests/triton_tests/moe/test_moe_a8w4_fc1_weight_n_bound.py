# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Declared FC1 N bound through the public wrapper and frozen B12 frontend."""

import importlib

import pytest
import torch


@pytest.fixture(scope="module")
def bank():
    from ow_bench.sparse_fc1_buffers_common import weights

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
    from ow_bench import sparse_fc1_buffers_common as gate
    from ow_bench.fc1_weight_n_bound_reference import call

    if get_arch() != "gfx1250":
        pytest.skip("FC1 N bound requires gfx1250")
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
            front, moe, route, hidden, router, a13, a2, kwargs, mode, original=original
        )
        assert audit["fc1_launches"] == audit["fc2_launches"] == 1
        assert audit["weight_n_2880_launches"] == int(mode)
        assert audit["zero_weight_k_1440_launches"] == 1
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
    from ow_bench.sparse_fc1_buffers_common import weights

    x, scale, rd, _ = make_inputs(168, pattern)
    _, kwargs = weights(seed)
    return (
        x,
        kwargs["w13_weight"],
        kwargs["w13_weight_scale"],
        scale,
        kwargs["w13_weight_bias"],
        rd,
    )
