# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Public FC2 combined-payload exact stages, fallbacks and live graph replay."""

from functools import partial
import importlib

import pytest
import torch

from aiter.ops.triton.utils._triton.arch_info import get_arch
from ow_bench.b8_audit import audit_flags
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
def banks(request):
    if get_arch() != "gfx1250":
        pytest.skip("Combined FC2 transfer requires gfx1250")
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    weights = make_weights(request.param)
    replacement = make_weights(request.param + 100)
    packed = mod.pack_moe_fc2_weight_scales(weights[1][0], weights[1][1])
    changed = mod.pack_moe_fc2_weight_scales(replacement[1][0], replacement[1][1])
    return weights, packed, replacement, changed


@pytest.fixture
def wrapper(monkeypatch):
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_GPT_OSS_FC2_COMBINED_WEIGHT_SCALES", False)
    for name in (
        "_32K_MOE_UP_ROW_TILES",
        "_GPT_OSS_SPARSE_FC1_WMMA",
        "_GPT_OSS_SPARSE_FC1_EPILOGUE",
        "_MOE_GENERAL_FC1",
        "_MOE_GENERAL_FC2",
    ):
        monkeypatch.setattr(mod, name, True)
    kernel = mod._moe_gemm_a8w4_decode_gluon
    state = dict(expected=False, packed=None, fc1=0, fc2=0, engaged=0)

    class Audit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kw):
                bound = dict(zip(kernel.arg_names, pos)) | kw
                audit_flags(bound)
                if bound["APPLY_SWIGLU"]:
                    assert (
                        not bound["COMBINED_WEIGHT_SCALES"] and bound["PackedW"] is None
                    )
                    state["fc1"] += 1
                else:
                    assert bound["WEIGHT_K_LIMIT"] == 1440
                    enabled = (
                        state["expected"]
                        and bound["num_tokens"] == 672
                        and bound["B"] is not None
                    )
                    assert bound["COMBINED_WEIGHT_SCALES"] is enabled
                    assert bound["PackedW"] is (state["packed"] if enabled else None)
                    assert bound["N"] == 2880 and bound["K"] == 1536
                    assert bound["grid_n"] == 12 and grid == (bound["grid_m"] * 12,)
                    state["fc2"] += 1
                    state["engaged"] += int(enabled)
                return launch(*pos, **kw)

            return checked

    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", Audit())
    yield mod, state
    assert state["fc1"] and state["fc2"], "Expected actual public-wrapper launches"


def stages(mod, state, case, weights, packed, enabled, supplied=True):
    mod._GPT_OSS_FC2_COMBINED_WEIGHT_SCALES = enabled
    state["expected"] = enabled and supplied
    state["packed"] = packed
    intermediate = up(partial(mod.moe_gemm_a8w4, zero_padded_N=2880), case, weights)
    fc2 = partial(
        mod.moe_gemm_a8w4,
        zero_padded_K=1440,
        combined_weight_scales=packed if supplied else None,
    )
    raw = down(fc2, intermediate, case, weights, False)
    final = down(fc2, intermediate, case, weights, True)
    return intermediate, raw, final


CASES = [
    (batch, pattern, None, "fp32", True)
    for batch in (8, 44, 168)
    for pattern in ("random", "uniform", "tied", "skewed", "concentrated")
]
CASES += [
    (168, "boundary", count, "fp32", True)
    for count in (1, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 168)
]
CASES += [
    (168, "boundary", count, gamma, bias)
    for count in (15, 17)
    for gamma, bias in (("none", True), ("bf16", True), ("fp32", False))
]


@pytest.mark.parametrize("batch,pattern,count,gamma,bias", CASES)
def test_fc2_combined_stages_exact(wrapper, banks, batch, pattern, count, gamma, bias):
    mod, state = wrapper
    original, packed, replacement, changed = banks
    weights = [(w, s, b if bias else None, layout) for w, s, b, layout in original]
    case = boundary_inputs(count) if count is not None else make_inputs(batch, pattern)
    if gamma == "none":
        case[2].gate_scal = None
    elif gamma == "bf16":
        case[2].gate_scal = case[2].gate_scal.bfloat16()
    expected = stages(mod, state, case, weights, packed, False)
    actual = stages(mod, state, case, weights, packed, True)
    for a, b in zip(actual, expected, strict=True):
        assert_exact(a, b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, state, case, weights, packed, True)
    try:
        for changed_input in (False, True):
            if changed_input:
                case[0].copy_(case[0].float().mul(0.5).to(case[0].dtype))
            expected = stages(mod, state, case, weights, packed, False)
            for output in replay:
                output.view(torch.uint8).fill_(0x7F)
            graph.replay()
            torch.cuda.synchronize()
            for a, b in zip(replay, expected, strict=True):
                assert_exact(a, b)
        assert bool(state["engaged"]) == (batch == 168 and bias)
    finally:
        graph.reset()


@pytest.mark.parametrize("low,high", [(16, 17), (32, 33)])
def test_fc2_combined_changed_metadata_and_weights(wrapper, banks, low, high):
    mod, state = wrapper
    original, packed, replacement, changed = banks
    weights = [
        (w.clone(), s.clone(), b.clone(), layout) for w, s, b, layout in original
    ]
    replay_packed = packed.clone()
    states = {count: boundary_inputs(count) for count in (low, high)}
    case = boundary_inputs(low)
    stages(mod, state, case, weights, replay_packed, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, state, case, weights, replay_packed, True)
    try:
        for i, count in enumerate((low, high, low, high, low)):
            copy_routing_case(case, states[count])
            bank = replacement if i % 2 else original
            for current, new in zip(weights, bank, strict=True):
                for destination, source in zip(current[:3], new[:3], strict=True):
                    destination.copy_(source)
            replay_packed.copy_(changed if i % 2 else packed)
            expected = stages(mod, state, case, weights, replay_packed, False)
            for output in replay:
                output.view(torch.uint8).fill_(0x7F)
            graph.replay()
            torch.cuda.synchronize()
            for a, b in zip(replay, expected, strict=True):
                assert_exact(a, b)
        assert state["engaged"]
    finally:
        graph.reset()


def test_fc2_combined_missing_payload_fallback(wrapper, banks):
    mod, state = wrapper
    weights, packed, _, _ = banks
    case = make_inputs(168, "random")
    expected = stages(mod, state, case, weights, packed, False)
    actual = stages(mod, state, case, weights, packed, True, supplied=False)
    for a, b in zip(actual, expected, strict=True):
        assert_exact(a, b)
    assert not state["engaged"]
