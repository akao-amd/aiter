# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Compare source-FP8 gather with B12 sorted sparse FC1 at routing boundaries."""

import importlib
from functools import partial

import pytest
import torch

from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.test_moe_a8w4_sparse_rows import boundary_inputs
from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
    assert_exact,
    disable_tdm_gather,
    down,
    make_inputs,
    make_weights,
    up,
)
from ow_bench.fc1_source_fp8_gather_audit import SourceGatherAudit


@pytest.fixture(scope="module", params=[51, 52])
def weights(request):
    return make_weights(request.param)


@pytest.mark.parametrize("index_dtype", [torch.uint16, torch.int32])
@pytest.mark.parametrize(
    "pattern,count",
    [(p, None) for p in ("random", "uniform", "tied", "skewed", "concentrated")]
    + [("boundary", n) for n in (1, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 168)],
)
def test_source_fp8_exact(monkeypatch, weights, index_dtype, pattern, count):
    if get_arch() != "gfx1250":
        pytest.skip("Primary source-FP8 gather requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    for name in (
        "_32K_MOE_UP_ROW_TILES",
        "_GPT_OSS_SPARSE_FC1_WMMA",
        "_GPT_OSS_SPARSE_FC1_EPILOGUE",
    ):
        monkeypatch.setattr(mod, name, True)
    case = boundary_inputs(count) if count is not None else make_inputs(168, pattern)
    # scatter[gate] gives the sorted row; every gate carries the same source FP8 row.
    source = case[0][case[3].long().view(168, 4)[:, 0]].contiguous()
    gather = torch.argsort(case[3].long()).to(index_dtype)
    candidate_case = (source, *case[1:])
    stock = partial(mod.moe_gemm_a8w4, zero_padded_N=2880)
    candidate = partial(stock, gather_indx=gather, source_fp8_gather=True)
    kernel = mod._moe_gemm_a8w4_decode_gluon

    def call(enabled):
        audit = SourceGatherAudit(kernel, enabled)
        with monkeypatch.context() as p:
            p.setattr(mod, "_moe_gemm_a8w4_decode_gluon", audit)
            first = up(
                candidate if enabled else stock,
                candidate_case if enabled else case,
                weights,
            )
            final = down(
                partial(mod.moe_gemm_a8w4, zero_padded_K=1440),
                first,
                case,
                weights,
                True,
            )
        assert len(audit.raw_fc2) == 1
        audit.summary()
        return first, audit.raw_fc2[0], final

    expected = call(False)
    actual = call(True)
    for a, b in zip(actual, expected):
        assert_exact(a, b)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = call(True)
    for changed in (False, True):
        if changed:
            source.copy_((source.float() * 0.5).to(source.dtype))
            case[0].copy_(source[gather.long() // 4])
        expected = call(False)
        for tensor in replay:
            tensor.view(torch.uint8).fill_(0x7F)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(replay, expected):
            assert_exact(a, b)
    graph.reset()
