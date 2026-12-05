# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Check declared FC1 padding, exact stages and graph replay through the public wrapper."""

import importlib
from functools import partial
from unittest.mock import patch

from ow_bench.b8_audit import audit_flags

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
    kernel = mod._moe_gemm_a8w4_decode_gluon
    original = mod.moe_gemm_a8w4
    state = dict(expected=False, actual=[], eligible_calls=0)

    class KernelAudit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*args, **kwargs):
                bound = dict(zip(kernel.arg_names, args)) | kwargs
                audit_flags(
                    bound,
                    mod._GPT_OSS_SPARSE_FC1_WMMA,
                    mod._GPT_OSS_SPARSE_FC1_EPILOGUE,
                )
                if bound["APPLY_SWIGLU"]:
                    actual = bound["ZERO_PAD_N"]
                    assert actual == state["expected"]
                    state["actual"].append(actual)
                    expected_n = (
                        23
                        if actual
                        else (bound["N"] + bound["BLOCK_N"] - 1) // bound["BLOCK_N"]
                    )
                    assert bound["grid_n"] == expected_n
                    assert grid == (bound["grid_m"] * expected_n,)
                    if actual:
                        assert bound["N"] == 3072 and bound["K"] == 2944
                        assert bound["BLOCK_M"] == 32 and bound["BLOCK_N"] == 128
                        assert bound["num_warps"] == 4 and bound["ROW_TILE_FACTOR"] == 2
                else:
                    assert not bound["ZERO_PAD_N"]
                return launch(*args, **kwargs)

            return checked

    def audited_moe(*args, **kwargs):
        state["expected"] = (
            kwargs.get("zero_padded_N") == 2880 and args[0].shape[0] == 672
        )
        state["eligible_calls"] += int(state["expected"])
        return original(*args, **kwargs)

    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", KernelAudit())
    monkeypatch.setattr(mod, "moe_gemm_a8w4", audited_moe)
    yield state
    assert state["actual"] and any(state["actual"]) == bool(state["eligible_calls"])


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
def test_zero_padding_rows_exact(
    monkeypatch, weights, batch, pattern, count, bias_enabled, residual, launch_audit
):
    if get_arch() != "gfx1250":
        pytest.skip("FC1 zero-padding requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    case = boundary_inputs(count) if count is not None else make_inputs(batch, pattern)
    if not bias_enabled:
        weights = [(w, scale, None, layout) for w, scale, _, layout in weights]
    stock_up_moe = partial(mod.moe_gemm_a8w4, swiglu_add_residual=residual)
    up_moe = partial(stock_up_moe, zero_padded_N=2880)
    expected_up = up(stock_up_moe, case, weights)
    expected_down = down(mod.moe_gemm_a8w4, expected_up, case, weights, False)
    expected_final = down(mod.moe_gemm_a8w4, expected_up, case, weights, True)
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
    expected_up = up(stock_up_moe, case, weights)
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
def test_zero_padding_histogram_graph_transition(
    monkeypatch, weights, low, high, launch_audit
):
    if get_arch() != "gfx1250":
        pytest.skip("FC1 zero-padding requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    states = {count: boundary_inputs(count) for count in (low, high)}
    case = boundary_inputs(low)
    padded_moe = partial(mod.moe_gemm_a8w4, zero_padded_N=2880)
    warm_up = up(padded_moe, case, weights)
    down(mod.moe_gemm_a8w4, warm_up, case, weights, False)
    down(mod.moe_gemm_a8w4, warm_up, case, weights, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_up = up(padded_moe, case, weights)
        graph_down = down(mod.moe_gemm_a8w4, graph_up, case, weights, False)
        graph_final = down(mod.moe_gemm_a8w4, graph_up, case, weights, True)
    # Both directions must use the same graph and current matching routing data.
    for count in (low, high, low, high, low):
        copy_routing_case(case, states[count])
        assert int(case[2].expt_data.hist[0]) == count
        expected_up = up(mod.moe_gemm_a8w4, case, weights)
        expected_down = down(mod.moe_gemm_a8w4, expected_up, case, weights, False)
        expected_final = down(mod.moe_gemm_a8w4, expected_up, case, weights, True)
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


def test_nonzero_tail_without_declaration(monkeypatch, weights, launch_audit):
    if get_arch() != "gfx1250":
        pytest.skip("FC1 zero-padding requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    case = make_inputs(168, "random")
    w, scale, bias, layout = weights[0]
    bias = bias.clone()
    bias[:, 2944:] = 0.5
    altered = [(w, scale, bias, layout), weights[1]]
    expected_up = up(mod.moe_gemm_a8w4, case, altered)
    assert torch.count_nonzero(expected_up[:, 1472:].view(torch.uint8)).item() > 0
    expected_final = down(mod.moe_gemm_a8w4, expected_up, case, altered, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_up = up(mod.moe_gemm_a8w4, case, altered)
        graph_final = down(mod.moe_gemm_a8w4, graph_up, case, altered, True)
    for result in (graph_up, graph_final):
        result.view(torch.uint8).fill_(0x7F)
    graph.replay()
    torch.cuda.synchronize()
    assert_exact(graph_up, expected_up)
    assert_exact(graph_final, expected_final)
    assert not any(launch_audit["actual"])
    graph.reset()


@pytest.mark.parametrize(
    "sparse_wmma,sparse_epilogue",
    [(False, False), (True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("low,high", [(16, 17), (32, 33)])
def test_b8_sparse_zero_tail_interaction(
    monkeypatch, weights, launch_audit, sparse_wmma, sparse_epilogue, low, high
):
    if get_arch() != "gfx1250":
        pytest.skip("B8 sparse zero-tail interaction requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    states = {count: boundary_inputs(count) for count in (low, high)}
    case = boundary_inputs(low)
    padded = partial(mod.moe_gemm_a8w4, zero_padded_N=2880)
    with patch.object(mod, "_GPT_OSS_SPARSE_FC1_WMMA", sparse_wmma), patch.object(
        mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", sparse_epilogue
    ):
        warm = up(padded, case, weights)
        down(mod.moe_gemm_a8w4, warm, case, weights, False)
        down(mod.moe_gemm_a8w4, warm, case, weights, True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay_up = up(padded, case, weights)
            replay_down = down(mod.moe_gemm_a8w4, replay_up, case, weights, False)
            replay_final = down(mod.moe_gemm_a8w4, replay_up, case, weights, True)
    for count in (low, high, low, high, low):
        copy_routing_case(case, states[count])
        with patch.object(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True), patch.object(
            mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True
        ):
            expected_up = up(mod.moe_gemm_a8w4, case, weights)
            expected_down = down(mod.moe_gemm_a8w4, expected_up, case, weights, False)
            expected_final = down(mod.moe_gemm_a8w4, expected_up, case, weights, True)
        for output in (replay_up, replay_down, replay_final):
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.count_nonzero(replay_up[:, 1472:].view(torch.uint8)).item() == 0
        for actual, expected in zip(
            (replay_up, replay_down, replay_final),
            (expected_up, expected_down, expected_final),
        ):
            assert_exact(actual, expected)
    graph.reset()
