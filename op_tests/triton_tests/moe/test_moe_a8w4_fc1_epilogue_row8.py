# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Check FC1 eight-row sparse epilogue grouping against B12 with sparse/zero-tail FC1 retained."""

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


@pytest.fixture
def wrapper(monkeypatch):
    if get_arch() != "gfx1250":
        pytest.skip("FC1 eight-row epilogue measurement requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    for name in (
        "_32K_MOE_UP_ROW_TILES",
        "_GPT_OSS_SPARSE_FC1_WMMA",
        "_GPT_OSS_SPARSE_FC1_EPILOGUE",
        "_MOE_GENERAL_FC1",
        "_MOE_GENERAL_FC2",
    ):
        monkeypatch.setattr(mod, name, True)
    monkeypatch.setattr(mod, "_GPT_OSS_FC1_EPILOGUE_ROW8", False)
    kernel = mod._moe_gemm_a8w4_decode_gluon
    state = dict(fc1=0, fc2=0, candidate=0, expected=False, declared=True, sparse=True)

    class KernelAudit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kwargs):
                bound = dict(zip(kernel.arg_names, pos)) | kwargs
                audit_flags(bound, sparse_wmma=state["sparse"])
                fc1 = bound["APPLY_SWIGLU"]
                enabled = bool(
                    fc1
                    and state["expected"]
                    and state["declared"]
                    and state["sparse"]
                    and bound["num_tokens"] == 672
                )
                assert type(bound["FC1_EPILOGUE_ROW8"]) is bool
                assert bound["FC1_EPILOGUE_ROW8"] == enabled
                if fc1:
                    small_batch = bound["num_tokens"] == 32
                    assert bound["ZERO_PAD_N"] == bool(
                        state["declared"] and not small_batch
                    )
                    assert bound["WEIGHT_K_LIMIT"] == 0
                    assert (bound["N"], bound["K"]) == (3072, 2944)
                    assert bound["ROW_TILE_FACTOR"] == (1 if small_batch else 2)
                    assert tuple(
                        bound[k]
                        for k in (
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "NUM_BUFFERS",
                            "num_warps",
                        )
                    ) == ((16, 256, 256, 2, 4) if small_batch else (32, 128, 128, 3, 4))
                    state["fc1"] += 1
                    state["candidate"] += int(enabled)
                else:
                    assert not bound["ZERO_PAD_N"]
                    assert bound["WEIGHT_K_LIMIT"] == 1440
                    assert (bound["N"], bound["K"]) == (2880, 1536)
                    assert tuple(
                        bound[k]
                        for k in (
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "NUM_BUFFERS",
                            "num_warps",
                        )
                    ) == (16, 256, 256, 2, 4)
                    assert bound["ROW_TILE_FACTOR"] == 1 and bound["grid_n"] == 12
                    state["fc2"] += 1
                assert grid == (bound["grid_m"] * bound["grid_n"],)
                return launch(*pos, **kwargs)

            return checked

    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", KernelAudit())
    yield mod, state
    assert state["fc1"] and state["fc2"]


def stages(mod, state, case, weights, enabled):
    state["expected"] = enabled
    mod._GPT_OSS_FC1_EPILOGUE_ROW8 = enabled
    intermediate = up(
        partial(mod.moe_gemm_a8w4, zero_padded_N=2880 if state["declared"] else None),
        case,
        weights,
    )
    fc2 = partial(mod.moe_gemm_a8w4, zero_padded_K=1440)
    return (
        intermediate,
        down(fc2, intermediate, case, weights, False),
        down(fc2, intermediate, case, weights, True),
    )


@pytest.mark.parametrize(
    "batch,pattern,count,bias_enabled,gamma_enabled",
    [
        (batch, pattern, None, True, True)
        for batch in (8, 44, 168)
        for pattern in ("random", "uniform", "tied", "skewed", "concentrated")
    ]
    + [
        (168, "boundary", count, True, True)
        for count in (
            1,
            7,
            8,
            9,
            15,
            16,
            17,
            23,
            24,
            25,
            31,
            32,
            33,
            48,
            49,
            64,
            65,
            168,
        )
    ]
    + [
        (168, "boundary", count, bias_enabled, gamma_enabled)
        for count in (7, 8, 9, 15, 17, 23, 24, 25)
        for bias_enabled, gamma_enabled in (
            (False, True),
            (True, False),
            (False, False),
        )
    ],
)
def test_fc1_epilogue_row8_stages_exact(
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
        if state["declared"]:
            assert (
                torch.count_nonzero(replay[0][:, 1472:].view(torch.uint8)).item() == 0
            )
    assert bool(state["candidate"]) == (batch == 168)
    graph.reset()


def test_fc1_epilogue_row8_live_weight_scale_graph(wrapper, weights):
    mod, state = wrapper
    case = make_inputs(168, "random")
    w, scale, bias, layout = weights[0]
    live_w, live_scale = w.clone(), scale.clone()
    changed_w, changed_scale = w.clone(), scale.clone()
    changed_w[:, :23040, :180].bitwise_xor_(0x11)
    changed_scale.bitwise_xor_(1)
    live = [(live_w, live_scale, bias, layout), weights[1]]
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
                previous.view(torch.uint8), expected[0].view(torch.uint8)
            )
        previous = expected[0]
        for output in replay:
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for actual, reference in zip(replay, expected):
            assert_exact(actual, reference)
    assert state["candidate"]
    graph.reset()


@pytest.mark.parametrize("low,high", [(8, 9), (16, 17), (24, 25), (32, 33)])
def test_fc1_epilogue_row8_histogram_transition(wrapper, weights, low, high):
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


@pytest.mark.parametrize("fallback", ["no_zero_tail", "no_sparse_wmma"])
def test_fc1_epilogue_row8_fallback(wrapper, weights, monkeypatch, fallback):
    mod, state = wrapper
    case = make_inputs(168, "random")
    if fallback == "no_zero_tail":
        state["declared"] = False
    else:
        state["sparse"] = False
        monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", False)
    expected = stages(mod, state, case, weights, False)
    actual = stages(mod, state, case, weights, True)
    for candidate, reference in zip(actual, expected):
        assert_exact(candidate, reference)
    assert state["candidate"] == 0
