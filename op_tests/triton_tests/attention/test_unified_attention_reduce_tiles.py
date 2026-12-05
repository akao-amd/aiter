# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1
"""Dispatch and numerical checks for opt-in gpt-oss decode reduction tiles."""

import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from aiter.ops.triton.utils._triton import arch_info

with (
    patch.object(arch_info, "get_arch", return_value="gfx1250")
    if not torch.cuda.is_available()
    else nullcontext()
):
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    from aiter.ops.triton.utils.types import e4m3_dtype


def _params():
    return SimpleNamespace(
        all_decode=True,
        shuffled_kv_cache=False,
        head_size=64,
        head_size_v=64,
        block_size=64,
        num_query_heads=32,
        num_kv_heads=4,
        num_queries_per_kv=8,
        q_dtype=e4m3_dtype,
        kv_cache_dtype=e4m3_dtype,
        v_cache_dtype=e4m3_dtype,
        num_sms=96,
        num_2d_prgms=672,
        max_seqlen_q=1,
        max_seqlen_k=32768,
        sliding_window=0,
        num_seqs=168,
    )


def test_opt_in_segment_limit(monkeypatch):
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_reduce_segments_kernel_gfx1250", object())
    p = _params()
    monkeypatch.setattr(ua, "_UA_TILED_REDUCE", False)
    assert ua.is_reduce_gluon_available(p, 8, "gluon")
    assert not ua.is_reduce_gluon_available(p, 16, "gluon")
    monkeypatch.setattr(ua, "_UA_TILED_REDUCE", True)
    assert ua.is_reduce_gluon_available(p, 16, "gluon")
    assert not ua.is_reduce_gluon_available(p, 32, "gluon")


@pytest.mark.parametrize(
    "field,value",
    [
        ("head_size", 128),
        ("head_size_v", 128),
        ("block_size", 128),
        ("num_query_heads", 64),
        ("num_kv_heads", 8),
        ("num_queries_per_kv", 4),
        ("q_dtype", torch.bfloat16),
        ("kv_cache_dtype", torch.bfloat16),
        ("v_cache_dtype", torch.bfloat16),
        ("all_decode", False),
        ("shuffled_kv_cache", True),
    ],
)
def test_other_shapes_do_not_opt_in(monkeypatch, field, value):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_TILED_REDUCE", True)
    p = _params()
    setattr(p, field, value)
    assert not ua._gfx1250_tiled_reduce_enabled(p, "gluon")


def test_other_backends_and_archs_do_not_opt_in(monkeypatch):
    monkeypatch.setattr(ua, "_UA_TILED_REDUCE", True)
    p = _params()
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    assert not ua._gfx1250_tiled_reduce_enabled(p, "triton")
    for arch in ("gfx950", "gfx1250-strict"):
        monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
        assert not ua._gfx1250_tiled_reduce_enabled(p, "gluon")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("batch,context", [(8, 2049), (168, 32768), (44, 131072)])
def test_reduce_tiles_numerical_and_replay(monkeypatch, batch, context):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 reduction experiment")
    from ow_bench.attention_decode_sweep import load_attention_reference

    generate_data = load_attention_reference().generate_data
    from op_tests.triton_tests.attention.mha_test_utils import paged_decode_case

    case = paged_decode_case(
        generate_data, (32, 4), batch, context, q_fp8=True, use_sinks=True
    )
    baseline = torch.empty_like(case.output)
    candidate = torch.empty_like(case.output)

    def check():
        torch.cuda.synchronize()
        assert torch.isfinite(candidate).all()
        torch.testing.assert_close(
            candidate.float(), baseline.float(), atol=1e-4, rtol=1e-2
        )

    monkeypatch.setattr(ua, "_UA_TILED_REDUCE", False)
    ua.unified_attention(out=baseline, **case.kwargs, backend="gluon")
    monkeypatch.setattr(ua, "_UA_TILED_REDUCE", True)
    ua.unified_attention(out=candidate, **case.kwargs, backend="gluon")
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ua.unified_attention(out=candidate, **case.kwargs, backend="gluon")
    for length1, length2 in ((64, 65), (65, 64)):
        case.kv_lens[1], case.kv_lens[2] = length1, length2
        case.query.view(torch.uint8).bitwise_xor_(0x80)
        monkeypatch.setattr(ua, "_UA_TILED_REDUCE", False)
        ua.unified_attention(out=baseline, **case.kwargs, backend="gluon")
        candidate.fill_(float("nan"))
        graph.replay()
        check()
