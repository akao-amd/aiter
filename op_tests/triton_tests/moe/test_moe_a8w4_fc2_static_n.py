# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Check fixed-N FC2 N specialization, exact stages and public-wrapper graph replay."""

import importlib
from functools import partial
from unittest.mock import patch

from ow_bench.fc2_static_n_audit import LaunchAudit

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


@pytest.fixture
def launch_audit(monkeypatch):
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True)
    original = mod.moe_gemm_a8w4
    audit = LaunchAudit(mod._moe_gemm_a8w4_decode_gluon)

    def audited_moe(*args, **kwargs):
        audit.mode = mod._GPT_OSS_FC2_STATIC_N
        return original(*args, **kwargs)

    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", audit)
    monkeypatch.setattr(mod, "moe_gemm_a8w4", audited_moe)
    yield audit
    audit.summary()


def selected_moe(mod, mode):
    def call(*args, **kwargs):
        with patch.object(mod, "_GPT_OSS_FC2_STATIC_N", mode):
            return mod.moe_gemm_a8w4(*args, **kwargs)

    return call


@pytest.mark.parametrize("static_n", [1])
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
def test_fc2_static_n_rows_exact(
    monkeypatch,
    weights,
    batch,
    pattern,
    count,
    bias_enabled,
    residual,
    launch_audit,
    static_n,
):
    if get_arch() != "gfx1250":
        pytest.skip("Fixed FC2 N require gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    case = boundary_inputs(count) if count is not None else make_inputs(batch, pattern)
    if not bias_enabled:
        weights = [(w, scale, None, layout) for w, scale, _, layout in weights]
    stock_moe = selected_moe(mod, 0)
    direct_moe = selected_moe(mod, static_n)
    stock_up_moe = partial(stock_moe, swiglu_add_residual=residual)
    up_moe = partial(direct_moe, swiglu_add_residual=residual)
    expected_up = up(stock_up_moe, case, weights)
    expected_down = down(stock_moe, expected_up, case, weights, False)
    expected_final = down(stock_moe, expected_up, case, weights, True)
    actual_up = up(up_moe, case, weights)
    actual_down = down(direct_moe, actual_up, case, weights, False)
    actual_final = down(direct_moe, actual_up, case, weights, True)
    for a, b in zip(
        (actual_up, actual_down, actual_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(a, b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay_up = up(up_moe, case, weights)
        replay_down = down(direct_moe, replay_up, case, weights, False)
        replay_final = down(direct_moe, replay_up, case, weights, True)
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
    expected_up = up(stock_up_moe, case, weights)
    expected_down = down(stock_moe, expected_up, case, weights, False)
    expected_final = down(stock_moe, expected_up, case, weights, True)
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(
        (replay_up, replay_down, replay_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(a, b)
    graph.reset()


def copy_routing_case(target, source):
    """Replace consistent routing contents without changing captured pointers."""
    for dst, src in (
        (target[0], source[0]),
        (target[1], source[1]),
        (target[3], source[3]),
    ):
        assert dst.shape == src.shape and dst.dtype == src.dtype
        dst.copy_(src)
    dst_rd, src_rd = target[2], source[2]
    for name in ("block_m", "n_expts_tot", "n_expts_act"):
        assert getattr(dst_rd, name) == getattr(src_rd, name)
    pairs = [(dst_rd, src_rd, name) for name in ("gate_scal", "expt_hist", "topk_ids")]
    pairs += [
        (dst_rd.expt_data, src_rd.expt_data, name)
        for name in ("hist", "token_offs_raw", "token_offs_pad", "block_pid_map")
    ]
    for dst_obj, src_obj, name in pairs:
        dst, src = getattr(dst_obj, name), getattr(src_obj, name)
        if dst is None or src is None:
            assert dst is None and src is None
            continue
        assert dst.shape == src.shape and dst.dtype == src.dtype
        dst.copy_(src)


@pytest.mark.parametrize("static_n", [1])
@pytest.mark.parametrize("low,high", [(16, 17), (32, 33)])
def test_fc2_static_n_histogram_graph_transition(
    monkeypatch, weights, low, high, launch_audit, static_n
):
    if get_arch() != "gfx1250":
        pytest.skip("Fixed FC2 N require gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    states = {count: boundary_inputs(count) for count in (low, high)}
    case = boundary_inputs(low)
    stock_moe = selected_moe(mod, 0)
    direct_moe = selected_moe(mod, static_n)
    warm_up = up(direct_moe, case, weights)
    down(direct_moe, warm_up, case, weights, False)
    down(direct_moe, warm_up, case, weights, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_up = up(direct_moe, case, weights)
        graph_down = down(direct_moe, graph_up, case, weights, False)
        graph_final = down(direct_moe, graph_up, case, weights, True)
    # Both directions must use the same graph and current matching routing data.
    for count in (low, high, low, high, low):
        copy_routing_case(case, states[count])
        assert int(case[2].expt_data.hist[0]) == count
        expected_up = up(stock_moe, case, weights)
        expected_down = down(stock_moe, expected_up, case, weights, False)
        expected_final = down(stock_moe, expected_up, case, weights, True)
        for output in (graph_up, graph_down, graph_final):
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for actual, expected in zip(
            (graph_up, graph_down, graph_final),
            (expected_up, expected_down, expected_final),
        ):
            assert_exact(actual, expected)
    graph.reset()


@pytest.mark.parametrize("static_n", [1])
def test_fc2_static_n_nonzero_last_k_tile(monkeypatch, weights, launch_audit, static_n):
    if get_arch() != "gfx1250":
        pytest.skip("Fixed FC2 N require gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    case = make_inputs(168, "random")
    full_k_weights = make_weights(151, full_fc2_k=True)
    w, ws, bias, layout = weights[0]
    bias = bias.clone()
    bias[:, 2880:] = 0.5
    altered = [(w, ws, bias, layout), full_k_weights[1]]
    stock_moe = selected_moe(mod, 0)
    direct_moe = selected_moe(mod, static_n)
    expected_up = up(stock_moe, case, altered)
    assert torch.count_nonzero(expected_up[:, 1440:].view(torch.uint8)).item() > 0
    expected_down = down(stock_moe, expected_up, case, altered, False)
    expected_final = down(stock_moe, expected_up, case, altered, True)
    actual_down = down(direct_moe, expected_up, case, altered, False)
    assert_exact(actual_down, expected_down)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_up = up(direct_moe, case, altered)
        graph_down = down(direct_moe, graph_up, case, altered, False)
        graph_final = down(direct_moe, graph_up, case, altered, True)
    for output in (graph_up, graph_down, graph_final):
        output.view(torch.uint8).fill_(0x7F)
    graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(
        (graph_up, graph_down, graph_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(actual, expected)
    # Captured scale pointers must deliver changed scale contents in all K tiles.
    altered[1][1].add_(1)
    expected_down = down(stock_moe, expected_up, case, altered, False)
    expected_final = down(stock_moe, expected_up, case, altered, True)
    graph.replay()
    torch.cuda.synchronize()
    assert_exact(graph_down, expected_down)
    assert_exact(graph_final, expected_final)
    assert launch_audit.enabled_launches["fc1"] == 0
    assert launch_audit.enabled_launches["fc2"] > 0
    graph.reset()


def test_fc2_static_n_last_64_output_columns(monkeypatch, weights, launch_audit):
    if get_arch() != "gfx1250":
        pytest.skip("Fixed FC2 N requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    case = make_inputs(168, "random")
    w, ws, bias, layout = weights[1]
    bias = bias.clone()
    altered = [weights[0], (w, ws, bias, layout)]
    stock_moe, selected = selected_moe(mod, 0), selected_moe(mod, 1)
    intermediate = up(stock_moe, case, altered)
    original = down(stock_moe, intermediate, case, altered, False)
    assert torch.count_nonzero(original[:, 2816:].view(torch.uint8)).item() > 0
    down(selected, intermediate, case, altered, False)
    down(selected, intermediate, case, altered, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        raw = down(selected, intermediate, case, altered, False)
        final = down(selected, intermediate, case, altered, True)
    # The last CTA has 64 valid and 192 masked columns; bias stays graph-resident.
    for changed in (False, True):
        if changed:
            bias[:, 2816:] += 64.0
        expected_raw = down(stock_moe, intermediate, case, altered, False)
        expected_final = down(stock_moe, intermediate, case, altered, True)
        assert_exact(expected_raw[:, :2816], original[:, :2816])
        if changed:
            assert not torch.equal(
                expected_raw[:, 2816:].contiguous().view(torch.uint8),
                original[:, 2816:].contiguous().view(torch.uint8),
            )
        for output in (raw, final):
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        assert_exact(raw, expected_raw)
        assert_exact(final, expected_final)
    graph.reset()
