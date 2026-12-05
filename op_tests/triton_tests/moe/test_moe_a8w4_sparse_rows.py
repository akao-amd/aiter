# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Check per-expert sparse WMMA rows through the public decode wrapper."""

import importlib
from functools import partial

import pytest
import torch

from aiter.ops.triton.moe.moe_routing.routing import routing
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
    assert_exact,
    disable_tdm_gather,
    down,
    make_inputs,
    make_weights,
    up,
)


def boundary_inputs(count):
    case = make_inputs(168, "random")
    xq, scale, _, old_scatter = case
    # Recover one activation per original token before assigning new experts.
    unsorted_x = xq[old_scatter.long().view(168, 4)[:, 0]]
    gen = torch.Generator(device="cuda").manual_seed(9000 + count)
    logits = torch.randn((168, 128), dtype=torch.float32, device="cuda", generator=gen)
    logits[:, 0] = -100
    logits[:count, 0] = 100
    rd, gather, scatter = routing(logits, 4, sm_first=False)
    assert int(rd.expt_hist[0]) == count
    return unsorted_x[gather.long() // 4], scale, rd, scatter


@pytest.fixture(scope="module", params=[51, 52])
def weights(request):
    return make_weights(request.param)


@pytest.mark.parametrize("wmma,epilogue", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize(
    "batch,pattern,count,bias_enabled,residual",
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
        (168, "boundary", count, bias_enabled, residual)
        for count in (15, 17)
        for bias_enabled, residual in ((False, True), (True, False), (False, False))
    ],
)
def test_sparse_fc1_rows_exact(
    monkeypatch, weights, batch, pattern, count, bias_enabled, residual, wmma, epilogue
):
    if get_arch() != "gfx1250":
        pytest.skip("Sparse FC1 WMMA rows require gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    case = boundary_inputs(count) if count is not None else make_inputs(batch, pattern)
    if not bias_enabled:
        weights = [(w, scale, None, layout) for w, scale, _, layout in weights]
    up_moe = partial(mod.moe_gemm_a8w4, swiglu_add_residual=residual)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", False)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", False)
    expected_up = up(up_moe, case, weights)
    expected_down = down(mod.moe_gemm_a8w4, expected_up, case, weights, False)
    expected_final = down(mod.moe_gemm_a8w4, expected_up, case, weights, True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", wmma)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", epilogue)
    actual_up = up(up_moe, case, weights)
    actual_down = down(mod.moe_gemm_a8w4, actual_up, case, weights, False)
    actual_final = down(mod.moe_gemm_a8w4, actual_up, case, weights, True)
    for a, b in zip(
        (actual_up, actual_down, actual_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(a, b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay_up = up(up_moe, case, weights)
        replay_down = down(mod.moe_gemm_a8w4, replay_up, case, weights, False)
        replay_final = down(mod.moe_gemm_a8w4, replay_up, case, weights, True)
    for t in (replay_up, replay_down, replay_final):
        t.view(torch.uint8).fill_(0x7F)
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(
        (replay_up, replay_down, replay_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(a, b)
    # Change captured activation contents to expose stale input or skipped valid rows.
    changed = case[0].float().mul(0.5).to(case[0].dtype)
    case[0].copy_(changed)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", False)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", False)
    expected_up = up(up_moe, case, weights)
    expected_down = down(mod.moe_gemm_a8w4, expected_up, case, weights, False)
    expected_final = down(mod.moe_gemm_a8w4, expected_up, case, weights, True)
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(
        (replay_up, replay_down, replay_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(a, b)
    graph.reset()
