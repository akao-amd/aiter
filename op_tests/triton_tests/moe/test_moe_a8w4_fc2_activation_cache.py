# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Compare the FC2 activation cache with the B11zk reference at served shapes."""

from contextlib import contextmanager
from functools import partial
import importlib
from unittest.mock import patch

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
def weights(request):
    return make_weights(request.param)


@pytest.fixture
def wrapper(monkeypatch):
    if get_arch() != "gfx1250":
        pytest.skip("FC2 activation cache requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True)
    state = dict(fc1=0, fc2=0, candidate=0, expected_weight_bound=0)

    class KernelAudit:
        def __init__(self, kernel, persistent=False):
            self.kernel, self.persistent = kernel, persistent

        def __getitem__(self, grid):
            launch = self.kernel[grid]

            def checked(*pos, **kwargs):
                bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
                if not self.persistent:
                    audit_flags(bound)
                if bound["APPLY_SWIGLU"]:
                    assert not self.persistent
                    assert bound["WEIGHT_K_LIMIT"] == 0
                    assert bound["ZERO_PAD_N"] == (
                        bound["num_tokens"] == 672
                        or (mod._MOE_GENERAL_FC1 and bound["BLOCK_M"] == 32)
                    )
                    state["fc1"] += 1
                else:
                    assert bound["WEIGHT_K_LIMIT"] == state["expected_weight_bound"]
                    enabled = (
                        mod._GPT_OSS_FC2_ACTIVATION_CACHE
                        and bound["WEIGHT_K_LIMIT"] == 1440
                        and bound["num_tokens"] == 672
                    )
                    assert self.persistent == enabled
                    assert bound["N"] == 2880 and bound["K"] == 1536
                    assert tuple(
                        bound[key]
                        for key in (
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "NUM_BUFFERS",
                            "num_warps",
                        )
                    ) == (16, 256, 256, 1 if self.persistent else 2, 4)
                    if self.persistent:
                        assert bound["CACHE_ACTIVATIONS"] and bound["N_ITERS"] == 2
                        assert bound["num_blocks_n"] == 12
                        assert grid == (bound["grid_m"] * 6,)
                        assert bound["GatherIndx"] is None and bound["XMxScale"] is None
                        assert not bound["HAS_MX_OUT"]
                    else:
                        assert bound["ROW_TILE_FACTOR"] == 1 and bound["grid_n"] == 12
                        assert grid == (bound["grid_m"] * 12,)
                    assert not enabled or bound["num_tokens"] == 672
                    state["fc2"] += 1
                    state["candidate"] += int(enabled)
                return launch(*pos, **kwargs)

            return checked

    monkeypatch.setattr(
        mod, "_moe_gemm_a8w4_decode_gluon", KernelAudit(mod._moe_gemm_a8w4_decode_gluon)
    )
    monkeypatch.setattr(
        mod,
        "_moe_gemm_a8w4_decode_persistent_gluon",
        KernelAudit(mod._moe_gemm_a8w4_decode_persistent_gluon, True),
    )
    yield mod, state
    assert state["fc1"] and state["fc2"]


@contextmanager
def enabled(mod, flag):
    with patch.object(mod, "_GPT_OSS_FC2_ACTIVATION_CACHE", flag):
        yield


def stages(mod, state, case, weights, flag):
    state["expected_weight_bound"] = (
        1440 if case[0].shape[0] == 672 or mod._MOE_GENERAL_FC2 else 0
    )
    with enabled(mod, flag):
        intermediate = up(partial(mod.moe_gemm_a8w4, zero_padded_N=2880), case, weights)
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
        for count in (1, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 168)
    ]
    + [
        (168, "boundary", count, bias, gamma)
        for count in (15, 17)
        for bias, gamma in ((False, True), (True, False), (False, False))
    ],
)
def test_activation_cache_stages_exact(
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
    assert bool(state["candidate"]) == (batch == 168)
    graph.reset()


@pytest.mark.parametrize("low,high", [(16, 17), (32, 33)])
def test_activation_cache_histogram_transition(wrapper, weights, low, high):
    mod, state = wrapper
    cases = {count: boundary_inputs(count) for count in (low, high)}
    case = boundary_inputs(low)
    stages(mod, state, case, weights, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, state, case, weights, True)
    for count in (low, high, low, high, low):
        copy_routing_case(case, cases[count])
        expected = stages(mod, state, case, weights, False)
        for output in replay:
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for candidate, reference in zip(replay, expected):
            assert_exact(candidate, reference)
    assert state["candidate"]
    graph.reset()


def test_activation_cache_nonzero_activation_padding(wrapper, weights):
    mod, state = wrapper
    case = make_inputs(168, "random")
    intermediate = stages(mod, state, case, weights, False)[0]
    gen = torch.Generator(device=intermediate.device).manual_seed(28001)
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
        outputs = []
        for flag in (False, True):
            with enabled(mod, flag):
                outputs.append(
                    down(
                        partial(mod.moe_gemm_a8w4, zero_padded_K=1440),
                        intermediate,
                        case,
                        weights,
                        scatter,
                    )
                )
        assert_exact(*outputs)
    assert state["candidate"]


def test_activation_cache_undeclared_weight_padding_falls_back(wrapper, weights):
    mod, state = wrapper
    case = make_inputs(168, "random")
    with enabled(mod, False):
        intermediate = up(partial(mod.moe_gemm_a8w4, zero_padded_N=2880), case, weights)
    gen = torch.Generator(device=intermediate.device).manual_seed(28002)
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
    altered = [weights[0], (changed, scale, bias, layout)]
    with enabled(mod, False):
        reference = down(mod.moe_gemm_a8w4, intermediate, case, altered, False)
        zero_padding = down(mod.moe_gemm_a8w4, intermediate, case, weights, False)
    with enabled(mod, True):
        candidate = down(mod.moe_gemm_a8w4, intermediate, case, altered, False)
    assert_exact(candidate, reference)
    assert not torch.equal(reference.view(torch.uint8), zero_padding.view(torch.uint8))
    assert not state["candidate"]
