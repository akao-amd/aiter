# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""FC2 separate N-tail launches through the public wrapper and frozen B14 frontend."""

import importlib

import pytest
import torch


@pytest.fixture(scope="module")
def bank():
    from ow_bench.fc2_streamed_pair_x_common import weights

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
    from ow_bench import fc2_streamed_pair_x_common as gate
    from ow_bench.fc2_separate_tail_reference import call

    if get_arch() != "gfx1250":
        pytest.skip("FC2 separate N-tail launches requires gfx1250")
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
        assert audit["logical_moe_calls"] == audit["fc1_launches"] == 1
        assert audit["fc2_launches"] == 1 + int(mode)
        assert audit["weight_n_2880_launches"] == 1
        assert audit["row8_fc1_launches"] == 1
        assert audit["zero_weight_k_1440_launches"] == 1 + int(mode)
        assert audit["fc2_tail_launches"] == int(mode)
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
    from ow_bench.fc2_streamed_pair_x_common import weights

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


@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("gamma_dtype", (torch.float32, torch.bfloat16, None))
@pytest.mark.parametrize("pattern", ("random", "skewed", "concentrated"))
@pytest.mark.parametrize("with_bias", (False, True))
def test_public_FC2_gamma_and_poisoned_output(
    monkeypatch, enabled, gamma_dtype, pattern, with_bias
):
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from ow_bench import fc2_streamed_pair_x_common as gate
    from ow_bench.fc2_streamed_pair_x_reference import reference

    if get_arch() != "gfx1250":
        pytest.skip("FC2 separate N-tail launches requires gfx1250")
    x, w, scales, scalar, bias, rd = make_bench_inputs(pattern=pattern)
    if not with_bias:
        bias = None
    gen = torch.Generator(device="cuda").manual_seed(7301)
    gamma = (
        None
        if gamma_dtype is None
        else torch.rand(672, dtype=gamma_dtype, device="cuda", generator=gen)
    )
    baseline = reference()[0]
    monkeypatch.setattr(moe, "_FC2_SEPARATE_N_TAIL", enabled)
    kernel = moe._moe_gemm_a8w4_decode_gluon
    witnesses = []

    class Witness:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kw):
                bound = dict(zip(kernel.arg_names, pos)) | kw
                assert bound["BLOCK_M"] == 16 and bound["ROW_TILE_FACTOR"] == 1
                index = len(witnesses) % (1 + int(enabled))
                tail = enabled and index == 1
                assert bound["FC2_N_TILE_OFFSET"] == (44 if tail else 0)
                assert bound["BLOCK_N"] == (64 if tail else 256)
                assert bound["grid_n"] == (1 if tail else (11 if enabled else 12))
                assert grid == (bound["grid_m"] * bound["grid_n"],)
                assert bound["WEIGHT_K_LIMIT"] == 1440
                assert bound["B"] is bias and bound["Gammas"] is gamma
                witnesses.append((enabled, gamma_dtype, with_bias))
                return launch(*pos, **kw)

            return checked

    monkeypatch.setattr(moe, "_moe_gemm_a8w4_decode_gluon", Witness())

    def call(wrapper):
        return wrapper.moe_gemm_a8w4(
            x,
            w,
            None,
            scales,
            scalar,
            None,
            bias,
            rd,
            gammas=gamma,
            swizzle_mx_scale="GFX1250_SCALE",
            out_dtype=torch.bfloat16,
            apply_swiglu=False,
            preshuffled=True,
            backend="gluon",
            zero_padded_K=1440,
        )

    expected = call(baseline)
    output = call(moe)
    gate.exact(output, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = call(moe)
    try:
        x.copy_((x.float() * 0.5).to(x.dtype))
        if gamma is not None:
            gamma.mul_(0.5)
        expected = call(baseline)
        gate.poison((replay,))
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        gate.exact(replay, expected)
        assert witnesses == [(enabled, gamma_dtype, with_bias)] * (
            2 * (1 + int(enabled))
        )
    finally:
        graph.reset()
