# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Check FC2 weight streaming cache hint against B12 with sparse/zero-tail FC1 retained."""

import importlib
from functools import partial

from ow_bench.b8_audit import audit_flags

import pytest
import torch

from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
    assert_exact,
    disable_tdm_gather,
    down,
    make_inputs,
    make_weights,
    up,
)
from op_tests.triton_tests.moe.test_moe_a8w4_zero_padding import (
    boundary_inputs,
    copy_routing_case,
)


@pytest.fixture(scope="module", params=[51, 52])
def weights(request):
    return make_weights(request.param)


@pytest.fixture(params=["weight_bound", "weight_stream"])
def wrapper(monkeypatch, request):
    if get_arch() != "gfx1250":
        pytest.skip("FC2 zero-weight K measurement requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True)
    monkeypatch.setattr(mod, "_MOE_GENERAL_FC1", False)
    monkeypatch.setattr(mod, "_MOE_GENERAL_FC2", False)
    monkeypatch.setattr(mod, "_GPT_OSS_FC2_WEIGHT_STREAM", False)
    kernel = mod._moe_gemm_a8w4_decode_gluon
    state = dict(
        fc1=0, fc2=0, candidate=0, expected=False, declared=True, mode=request.param
    )

    class KernelAudit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kwargs):
                bound = dict(zip(kernel.arg_names, pos)) | kwargs
                audit_flags(bound)
                if bound["APPLY_SWIGLU"]:
                    assert bound["ZERO_PAD_N"] == (bound["num_tokens"] == 672)
                    assert bound["WEIGHT_K_LIMIT"] == 0
                    assert bound["WEIGHT_STREAM"] is False
                    state["fc1"] += 1
                else:
                    enabled = state["expected"] and bound["num_tokens"] == 672
                    if state["mode"] == "weight_stream":
                        enabled = enabled and state["declared"]
                        limit = (
                            1440
                            if state["declared"] and bound["num_tokens"] == 672
                            else 0
                        )
                    else:
                        limit = 1440 if enabled else 0
                    assert bound["WEIGHT_K_LIMIT"] == limit
                    assert bound["WEIGHT_STREAM"] == bool(
                        enabled and state["mode"] == "weight_stream"
                    )
                    assert bound["N"] == 2880 and bound["K"] == 1536
                    tiles = (16, 256, 256, 2, 4)
                    assert (
                        tuple(
                            bound[key]
                            for key in (
                                "BLOCK_M",
                                "BLOCK_N",
                                "BLOCK_K",
                                "NUM_BUFFERS",
                                "num_warps",
                            )
                        )
                        == tiles
                    )
                    assert bound["grid_n"] == 12
                    assert bound["ROW_TILE_FACTOR"] == 1
                    assert grid == (bound["grid_m"] * 12,)
                    state["fc2"] += 1
                    state["candidate"] += int(enabled)
                return launch(*pos, **kwargs)

            return checked

    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", KernelAudit())
    yield mod, state
    assert state["fc1"] and state["fc2"]


def fc2_call(mod, state, enabled, declared=True):
    state["expected"] = enabled
    state["declared"] = declared
    mod._GPT_OSS_FC2_WEIGHT_STREAM = enabled and state["mode"] == "weight_stream"
    bound = declared and (enabled or state["mode"] == "weight_stream")
    return partial(mod.moe_gemm_a8w4, zero_padded_K=1440 if bound else None)


def stages(mod, state, case, weights, enabled):
    fc2 = fc2_call(mod, state, enabled)
    intermediate = up(partial(mod.moe_gemm_a8w4, zero_padded_N=2880), case, weights)
    raw = down(fc2, intermediate, case, weights, False)
    final = down(fc2, intermediate, case, weights, True)
    return intermediate, raw, final


@pytest.mark.parametrize(
    "batch,pattern,count,bias_enabled,gamma_enabled",
    [
        (batch, pattern, None, True, True)
        for batch in (8, 44, 168)
        for pattern in ("random", "uniform", "tied", "skewed", "concentrated")
    ]
    + [
        (168, "boundary", count, True, True)
        for count in (1, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 168)
    ]
    + [
        (168, "boundary", count, bias_enabled, gamma_enabled)
        for count in (15, 17)
        for bias_enabled, gamma_enabled in (
            (False, True),
            (True, False),
            (False, False),
        )
    ],
)
def test_fc2_zero_weight_k_stages_exact(
    wrapper, weights, batch, pattern, count, bias_enabled, gamma_enabled
):
    mod, state = wrapper
    case = boundary_inputs(count) if count is not None else make_inputs(batch, pattern)
    if not bias_enabled:
        weights = [(w, scale, None, layout) for w, scale, _, layout in weights]
    if not gamma_enabled:
        case[2].gate_scal = None
    expected = stages(mod, state, case, weights, False)
    actual = stages(mod, state, case, weights, True)
    for candidate, reference in zip(actual, expected):
        assert_exact(candidate, reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, state, case, weights, True)
    for changed in (False, True):
        if changed:
            case[0].copy_(case[0].float().mul(0.5).to(case[0].dtype))
        expected = stages(mod, state, case, weights, False)
        for output in replay:
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for candidate, reference in zip(replay, expected):
            assert_exact(candidate, reference)
        if batch == 168:
            assert (
                torch.count_nonzero(replay[0][:, 1472:].view(torch.uint8)).item() == 0
            )
    assert bool(state["candidate"]) == (batch == 168)
    graph.reset()


def test_fc2_zero_weight_k_live_weight_scale_graph(wrapper, weights):
    mod, state = wrapper
    case = make_inputs(168, "random")
    w, scale, bias, layout = weights[1]
    live_w, live_scale = w.clone(), scale.clone()
    changed_w, changed_scale = w.clone(), scale.clone()
    changed_w[:, :11520, :].bitwise_xor_(0x11)
    changed_scale.bitwise_xor_(1)
    live = [weights[0], (live_w, live_scale, bias, layout)]
    stages(mod, state, case, live, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, state, case, live, True)
    previous = None
    for mutation in ("original", "weights", "scales", "restore"):
        if mutation == "weights":
            live_w.copy_(changed_w)
        elif mutation == "scales":
            live_scale.copy_(changed_scale)
        elif mutation == "restore":
            live_w.copy_(w)
            live_scale.copy_(scale)
        expected = stages(mod, state, case, live, False)
        if mutation in ("weights", "scales"):
            assert not torch.equal(
                previous.view(torch.uint8), expected[1].view(torch.uint8)
            )
        previous = expected[1]
        for output in replay:
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for actual, reference in zip(replay, expected):
            assert_exact(actual, reference)
    assert state["candidate"]
    graph.reset()


@pytest.mark.parametrize("low,high", [(16, 17), (32, 33)])
def test_fc2_zero_weight_k_histogram_transition(wrapper, weights, low, high):
    mod, state = wrapper
    states = {count: boundary_inputs(count) for count in (low, high)}
    case = boundary_inputs(low)
    stages(mod, state, case, weights, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, state, case, weights, True)
    for count in (low, high, low, high, low):
        copy_routing_case(case, states[count])
        expected = stages(mod, state, case, weights, False)
        for output in replay:
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for candidate, reference in zip(replay, expected):
            assert_exact(candidate, reference)
        assert torch.count_nonzero(replay[0][:, 1472:].view(torch.uint8)).item() == 0
    assert state["candidate"]
    graph.reset()


def test_fc2_zero_weight_k_nonzero_activation_padding(wrapper, weights):
    mod, state = wrapper
    case = make_inputs(168, "random")
    intermediate = stages(mod, state, case, weights, False)[0]
    gen = torch.Generator(device=intermediate.device).manual_seed(24001)
    intermediate.copy_(
        (
            torch.randn(
                intermediate.shape,
                dtype=torch.float32,
                device=intermediate.device,
                generator=gen,
            )
            * 0.125
        ).to(intermediate.dtype)
    )
    assert torch.count_nonzero(intermediate[:, 1440:].view(torch.uint8)).item() > 0
    for scatter in (False, True):
        reference = down(
            fc2_call(mod, state, False), intermediate, case, weights, scatter
        )
        candidate = down(
            fc2_call(mod, state, True),
            intermediate,
            case,
            weights,
            scatter,
        )
        assert_exact(candidate, reference)
    assert state["candidate"]


def test_fc2_zero_weight_k_undeclared_tail_retains_stock(wrapper, weights):
    mod, state = wrapper
    case = make_inputs(168, "random")
    intermediate = stages(mod, state, case, weights, False)[0]
    gen = torch.Generator(device=intermediate.device).manual_seed(24002)
    intermediate.copy_(
        (
            torch.randn(
                intermediate.shape,
                dtype=torch.float32,
                device=intermediate.device,
                generator=gen,
            )
            * 0.125
        ).to(intermediate.dtype)
    )
    w, scale, bias, layout = weights[1]
    changed = torch.empty_strided(w.shape, w.stride(), dtype=w.dtype, device=w.device)
    changed.copy_(w)
    changed[:, 11520:, :].fill_(0x11)
    changed_weights = [weights[0], (changed, scale, bias, layout)]
    reference_call = fc2_call(mod, state, False, declared=False)
    zero_tail = down(reference_call, intermediate, case, weights, False)
    nonzero_tail = down(reference_call, intermediate, case, changed_weights, False)
    assert bool(torch.isfinite(nonzero_tail.float()).all())
    assert not torch.equal(zero_tail.view(torch.uint8), nonzero_tail.view(torch.uint8))
    if state["mode"] == "weight_stream":
        candidate = down(
            fc2_call(mod, state, True, declared=False),
            intermediate,
            case,
            changed_weights,
            False,
        )
        assert_exact(candidate, nonzero_tail)
    assert not state["candidate"]
