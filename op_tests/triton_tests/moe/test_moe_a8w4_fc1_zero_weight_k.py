# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Check the measured FC1 zero weight padding against B11zk with sparse/zero-tail FC1 retained."""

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
        pytest.skip("FC1 zero-weight K measurement requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True)
    kernel = mod._moe_gemm_a8w4_decode_gluon
    state = dict(
        fc1=0, fc2=0, candidate=0, expected=False, zero=True, wmma=True, epilogue=True
    )

    class KernelAudit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kwargs):
                bound = dict(zip(kernel.arg_names, pos)) | kwargs
                audit_flags(bound, state["wmma"], state["epilogue"])
                if bound["APPLY_SWIGLU"]:
                    primary = bound["num_tokens"] == 672
                    assert bound["ZERO_PAD_N"] == (primary and state["zero"])
                    enabled = state["expected"] and primary
                    assert bound["WEIGHT_K_LIMIT"] == (2880 if enabled else 0)
                    assert bound["N"] == 3072 and bound["K"] == 2944
                    assert bound["stride_w_n"] == 24576
                    assert bound["stride_w_e"] == 4718592
                    if primary:
                        assert (
                            bound["BLOCK_M"],
                            bound["BLOCK_N"],
                            bound["BLOCK_K"],
                            bound["NUM_BUFFERS"],
                            bound["num_warps"],
                            bound["ROW_TILE_FACTOR"],
                        ) == (32, 128, 128, 3, 4, 2)
                        assert bound["grid_n"] == (23 if state["zero"] else 24)
                    state["fc1"] += 1
                    state["candidate"] += int(enabled)
                else:
                    assert bound["WEIGHT_K_LIMIT"] == (
                        1440 if bound["num_tokens"] == 672 else 0
                    )
                    assert not bound["ZERO_PAD_N"]
                    assert bound["N"] == 2880 and bound["K"] == 1536
                    assert (
                        bound["BLOCK_M"],
                        bound["BLOCK_N"],
                        bound["BLOCK_K"],
                        bound["NUM_BUFFERS"],
                        bound["num_warps"],
                    ) == (16, 256, 256, 2, 4)
                    assert bound["grid_n"] == 12
                    state["fc2"] += 1
                assert grid == (bound["grid_m"] * bound["grid_n"],)
                return launch(*pos, **kwargs)

            return checked

    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", KernelAudit())
    yield mod, state
    assert state["fc1"] and state["fc2"]


def stages(mod, state, case, weights, enabled):
    state["expected"] = enabled
    fc1 = partial(
        mod.moe_gemm_a8w4,
        zero_padded_N=2880 if state["zero"] else None,
        zero_padded_K=2880 if enabled else None,
    )
    intermediate = up(fc1, case, weights)
    raw = down(
        partial(mod.moe_gemm_a8w4, zero_padded_K=1440),
        intermediate,
        case,
        weights,
        False,
    )
    final = down(
        partial(mod.moe_gemm_a8w4, zero_padded_K=1440),
        intermediate,
        case,
        weights,
        True,
    )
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
def test_fc1_zero_weight_k_stages_exact(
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


@pytest.mark.parametrize("low,high", [(16, 17), (32, 33)])
def test_fc1_zero_weight_k_histogram_transition(wrapper, weights, low, high):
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


def test_fc1_zero_weight_k_nonzero_activation_padding(wrapper, weights):
    mod, state = wrapper
    case = make_inputs(168, "random")
    case[0].view(torch.uint8)[:, 2880:].fill_(0x38)
    assert bool(torch.isfinite(case[0].float()).all())
    assert torch.count_nonzero(case[0][:, 2880:].view(torch.uint8)).item() > 0
    reference = stages(mod, state, case, weights, False)
    actual = stages(mod, state, case, weights, True)
    for candidate, expected in zip(actual, reference):
        assert_exact(candidate, expected)
    assert state["candidate"]


def test_fc1_zero_weight_k_undeclared_tail_retains_stock(wrapper, weights):
    mod, state = wrapper
    case = make_inputs(168, "random")
    stages(mod, state, case, weights, False)
    case[0].view(torch.uint8).fill_(0)
    case[0].view(torch.uint8)[:, 2880:].fill_(0x38)
    w, scale, bias, layout = weights[0]
    changed = torch.empty_strided(w.shape, w.stride(), dtype=w.dtype, device=w.device)
    changed.copy_(w)
    changed[:, 23040:23552, :180].fill_(0x11)
    changed_weights = [(changed, scale, bias, layout), weights[1]]
    state["expected"] = False
    zero_tail = up(partial(mod.moe_gemm_a8w4, zero_padded_N=2880), case, weights)
    nonzero_tail = up(
        partial(mod.moe_gemm_a8w4, zero_padded_N=2880), case, changed_weights
    )
    assert bool(torch.isfinite(nonzero_tail.float()).all())
    assert not torch.equal(zero_tail.view(torch.uint8), nonzero_tail.view(torch.uint8))
    assert not state["candidate"]


@pytest.mark.parametrize(
    "wmma,epilogue,zero",
    [(w, e, z) for w in (False, True) for e in (False, True) for z in (False, True)],
)
def test_fc1_zero_weight_k_feature_interactions(
    wrapper, weights, monkeypatch, wmma, epilogue, zero
):
    mod, state = wrapper
    state.update(wmma=wmma, epilogue=epilogue, zero=zero)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", wmma)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", epilogue)
    case = boundary_inputs(17)
    reference = stages(mod, state, case, weights, False)
    actual = stages(mod, state, case, weights, True)
    for candidate, expected in zip(actual, reference):
        assert_exact(candidate, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, state, case, weights, True)
    case[0].copy_(case[0].float().mul(0.5).to(case[0].dtype))
    reference = stages(mod, state, case, weights, False)
    for out in replay:
        out.view(torch.uint8).fill_(0x7F)
    graph.replay()
    torch.cuda.synchronize()
    for candidate, expected in zip(replay, reference):
        assert_exact(candidate, expected)
    assert state["candidate"]
    graph.reset()
