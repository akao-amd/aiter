# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1
"""Exact FC1 and MoE replay checks for gathered static FP8 input quantization."""

import importlib

import pytest
import torch

from aiter.ops.triton.moe.quant_moe import downcast_to_static_fp8
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
    assert_exact,
    disable_tdm_gather,
    down,
    make_inputs,
    make_weights,
    up,
)


def make_gather_inputs(batch, pattern, source_cols, dtype=torch.bfloat16):
    _, _, rd, scatter = make_inputs(batch, pattern)
    gather = torch.argsort(scatter.long()).to(torch.int32)
    gen = torch.Generator(device="cuda").manual_seed(7200 + batch)
    # Poisoned columns after the visible row detect an incorrect TDM K bound.
    storage = torch.full(
        (batch, source_cols + 128), float("nan"), dtype=dtype, device="cuda"
    )
    x = storage[:, :source_cols]
    x.copy_(torch.randn(x.shape, dtype=dtype, device="cuda", generator=gen) * 0.1)
    x[:, 2880:] = 0
    scale = torch.full((), 0.0273, dtype=torch.float32, device="cuda")
    return x, scale, rd, scatter, gather


def sorted_inputs(inputs):
    x, scale, rd, scatter, gather = inputs
    padded = torch.zeros((x.shape[0], 2944), dtype=x.dtype, device=x.device)
    padded[:, : x.shape[1]].copy_(x)
    q = downcast_to_static_fp8(padded[gather.long() // 4], scale)
    return q, scale, rd, scatter


def gathered_up(moe, inputs, weights, index_dtype):
    x, scale, rd, _, gather = inputs
    w, ws, bias, layout = weights[0]
    return moe(
        x,
        w,
        None,
        ws,
        scale,
        scale,
        bias,
        rd,
        gather_indx=gather.to(index_dtype),
        swizzle_mx_scale=layout,
        out_dtype=torch.float8_e4m3fn,
        apply_swiglu=True,
        alpha=1.702,
        limit=7.0,
        preshuffled=True,
        backend="gluon",
        gather_quant_k=2944,
    )


@pytest.fixture(scope="module")
def weights():
    if get_arch() != "gfx1250":
        pytest.skip("Gathered input quantization requires gfx1250.")
    return make_weights(51)


@pytest.mark.parametrize("batch", [8, 44, 168])
@pytest.mark.parametrize(
    "pattern", ["random", "uniform", "tied", "skewed", "concentrated"]
)
@pytest.mark.parametrize("source_cols", [2880, 2944])
@pytest.mark.parametrize("index_dtype", [torch.uint16, torch.int32])
@pytest.mark.parametrize("paired", [False, True])
def test_gather_quant_exact(
    monkeypatch, weights, batch, pattern, source_cols, index_dtype, paired
):
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", paired)
    inputs = make_gather_inputs(batch, pattern, source_cols)
    stock_inputs = sorted_inputs(inputs)
    expected_up = up(mod.moe_gemm_a8w4, stock_inputs, weights)
    expected_final = down(mod.moe_gemm_a8w4, expected_up, stock_inputs, weights, True)
    candidate = gathered_up(mod.moe_gemm_a8w4, inputs, weights, index_dtype)
    assert_exact(candidate, expected_up)
    assert_exact(
        down(mod.moe_gemm_a8w4, candidate, stock_inputs, weights, True), expected_final
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_up = gathered_up(mod.moe_gemm_a8w4, inputs, weights, index_dtype)
        graph_final = down(mod.moe_gemm_a8w4, graph_up, stock_inputs, weights, True)
    for change_input in (False, True):
        if change_input:
            inputs[0].mul_(-0.75)
            stock_inputs = sorted_inputs(inputs)
            expected_up = up(mod.moe_gemm_a8w4, stock_inputs, weights)
            expected_final = down(
                mod.moe_gemm_a8w4, expected_up, stock_inputs, weights, True
            )
        graph_up.view(torch.uint8).fill_(0x7F)
        graph_final.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert_exact(graph_up, expected_up)
        assert_exact(graph_final, expected_final)


def test_gather_quant_fp16(monkeypatch, weights):
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", False)
    inputs = make_gather_inputs(44, "random", 2880, torch.float16)
    stock = up(mod.moe_gemm_a8w4, sorted_inputs(inputs), weights)
    assert_exact(gathered_up(mod.moe_gemm_a8w4, inputs, weights, torch.uint16), stock)


@pytest.mark.parametrize("padded_k", [2816, 2943, 3200])
def test_gather_quant_reject_k(monkeypatch, weights, padded_k):
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    x, scale, rd, _, gather = make_gather_inputs(44, "random", 2880)
    w, ws, bias, layout = weights[0]
    with pytest.raises(AssertionError):
        mod.moe_gemm_a8w4(
            x,
            w,
            None,
            ws,
            scale,
            scale,
            bias,
            rd,
            gather_indx=gather,
            swizzle_mx_scale=layout,
            preshuffled=True,
            backend="gluon",
            gather_quant_k=padded_k,
        )
