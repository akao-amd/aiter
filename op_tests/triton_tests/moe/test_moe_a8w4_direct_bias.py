# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Check direct FP32 bias loads, exact stages and public-wrapper graph replay."""

import importlib
from functools import partial
from unittest.mock import patch

from ow_bench.moe_direct_bias_audit import LaunchAudit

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
    original = mod.moe_gemm_a8w4
    audit = LaunchAudit(mod._moe_gemm_a8w4_decode_gluon)

    def audited_moe(*args, **kwargs):
        audit.enabled = mod._GPT_OSS_MOE_DIRECT_BIAS
        return original(*args, **kwargs)

    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", audit)
    monkeypatch.setattr(mod, "moe_gemm_a8w4", audited_moe)
    yield audit
    audit.summary()


def selected_moe(mod, enabled):
    def call(*args, **kwargs):
        with patch.object(mod, "_GPT_OSS_MOE_DIRECT_BIAS", enabled):
            return mod.moe_gemm_a8w4(*args, **kwargs)

    return call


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
def test_direct_bias_rows_exact(
    monkeypatch, weights, batch, pattern, count, bias_enabled, residual, launch_audit
):
    if get_arch() != "gfx1250":
        pytest.skip("Direct bias requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    case = boundary_inputs(count) if count is not None else make_inputs(batch, pattern)
    if not bias_enabled:
        weights = [(w, scale, None, layout) for w, scale, _, layout in weights]
    stock_moe = selected_moe(mod, False)
    direct_moe = selected_moe(mod, True)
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


@pytest.mark.parametrize("low,high", [(16, 17), (32, 33)])
def test_direct_bias_histogram_graph_transition(
    monkeypatch, weights, low, high, launch_audit
):
    if get_arch() != "gfx1250":
        pytest.skip("Direct bias requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    states = {count: boundary_inputs(count) for count in (low, high)}
    case = boundary_inputs(low)
    stock_moe = selected_moe(mod, False)
    direct_moe = selected_moe(mod, True)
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


@pytest.mark.parametrize("bias_offset", [0, 1, 3])
def test_direct_bias_strided_and_nonzero_tail(
    monkeypatch, weights, bias_offset, launch_audit
):
    if get_arch() != "gfx1250":
        pytest.skip("Direct bias requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    case = make_inputs(168, "random")
    stock_moe = selected_moe(mod, False)
    direct_moe = selected_moe(mod, True)
    altered = []
    for w, scale, bias, layout in weights:
        storage = torch.full(
            (128, bias.shape[1] + 17), float("nan"), dtype=torch.float32, device="cuda"
        )
        cropped = storage[:, bias_offset : bias_offset + bias.shape[1]]
        cropped.copy_(bias)
        if bias.shape[1] == 3072:
            cropped[:, 2944:] = 0.5
        altered.append((w, scale, cropped, layout))
    # Keep the stock TDM reference aligned; direct loads use the cropped pointer.
    reference = [
        (w, scale, bias.contiguous(), layout) for w, scale, bias, layout in altered
    ]
    expected_up = up(stock_moe, case, reference)
    assert torch.count_nonzero(expected_up[:, 1472:].view(torch.uint8)).item() > 0
    expected_down = down(stock_moe, expected_up, case, reference, False)
    expected_final = down(stock_moe, expected_up, case, reference, True)
    actual_up = up(direct_moe, case, altered)
    actual_down = down(direct_moe, actual_up, case, altered, False)
    actual_final = down(direct_moe, actual_up, case, altered, True)
    for actual, expected in zip(
        (actual_up, actual_down, actual_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(actual, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_up = up(direct_moe, case, altered)
        graph_down = down(direct_moe, graph_up, case, altered, False)
        graph_final = down(direct_moe, graph_up, case, altered, True)
    for result in (graph_up, graph_down, graph_final):
        result.view(torch.uint8).fill_(0x7F)
    graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(
        (graph_up, graph_down, graph_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(actual, expected)
    assert all(launch_audit.enabled_launches[p] > 0 for p in ("fc1", "fc2"))
    # Bias pointers stay captured; replay must read their new contents.
    for _, _, bias, _ in altered:
        bias.mul_(0.5)
    # Keep the stock TDM reference aligned; direct loads use the cropped pointer.
    reference = [
        (w, scale, bias.contiguous(), layout) for w, scale, bias, layout in altered
    ]
    expected_up = up(stock_moe, case, reference)
    expected_down = down(stock_moe, expected_up, case, reference, False)
    expected_final = down(stock_moe, expected_up, case, reference, True)
    for result in (graph_up, graph_down, graph_final):
        result.view(torch.uint8).fill_(0x7F)
    graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(
        (graph_up, graph_down, graph_final),
        (expected_up, expected_down, expected_final),
    ):
        assert_exact(actual, expected)
    graph.reset()
