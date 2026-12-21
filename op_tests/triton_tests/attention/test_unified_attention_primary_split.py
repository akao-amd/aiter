# SPDX-License-Identifier: MIT
"""Opt-in primary decode split: scope of the AITER_UA_PRIMARY_DECODE_SPLIT row (CPU)."""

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


class TensorMetadata:
    def __init__(self, shape, strides):
        self.shape, self.strides = shape, strides

    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]


def params():
    return SimpleNamespace(
        all_decode=True,
        num_seqs=168,
        num_query_heads=32,
        num_kv_heads=4,
        num_queries_per_kv=8,
        head_size=64,
        head_size_v=64,
        block_size=64,
        shuffled_kv_cache=False,
        sliding_window=0,
        softcap=0,
        use_alibi_slopes=False,
        use_qq_bias=False,
        bidirectional_query_block=False,
        output_scale=None,
        q_dtype=e4m3_dtype,
        kv_cache_dtype=e4m3_dtype,
        v_cache_dtype=e4m3_dtype,
        q=TensorMetadata((168, 32, 64), (2048, 64, 1)),
        k=TensorMetadata((200000, 64, 4, 64), (16384, 256, 64, 1)),
        v=TensorMetadata((200000, 64, 4, 64), (16384, 256, 64, 1)),
        max_seqlen_q=1,
        max_seqlen_k=32768,
        num_tokens=168,
        num_sms=96,
        num_2d_prgms=672,
    )


def choose(p, *, backend="gluon", use_gluon_3d=False, tile=64, segments=4):
    return ua._gfx1250_primary_decode_split(p, backend, use_gluon_3d, tile, segments)


def test_output_scale_takes_primary_split(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    p = params()
    p.output_scale = object()
    assert choose(p) == 2


def test_default_off_and_primary_shape(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", False)
    assert choose(params()) == 4
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    for capacity in (32768, 131072, 1048576):
        p = params()
        p.max_seqlen_k = capacity
        assert choose(p) == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("all_decode", False),
        ("num_seqs", 48),
        ("num_seqs", 167),
        ("num_seqs", 176),
        ("num_query_heads", 64),
        ("num_kv_heads", 8),
        ("num_queries_per_kv", 4),
        ("head_size", 128),
        ("head_size_v", 128),
        ("block_size", 128),
        ("shuffled_kv_cache", True),
        ("sliding_window", 128),
        ("softcap", 1.0),
        ("use_alibi_slopes", True),
        ("use_qq_bias", True),
        ("bidirectional_query_block", True),
        ("q_dtype", torch.bfloat16),
        ("kv_cache_dtype", torch.bfloat16),
        ("v_cache_dtype", torch.bfloat16),
    ],
)
def test_other_calls_keep_stock_split(monkeypatch, field, value):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    p = params()
    setattr(p, field, value)
    assert choose(p) == 4


def test_other_arch_backend_producer_and_tile_keep_stock(monkeypatch):
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    for arch in ("gfx950", "gfx1250-strict"):
        monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
        assert choose(params()) == 4
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    assert choose(params(), backend="triton") == 4
    assert choose(params(), use_gluon_3d=True) == 4
    assert choose(params(), tile=128) == 4
    assert choose(params(), segments=1) == 1


@pytest.mark.parametrize(
    "cache,dim", [("q", 2), ("k", 2), ("k", 3), ("v", 2), ("v", 3)]
)
def test_unsupported_strides_keep_stock(monkeypatch, cache, dim):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    p = params()
    tensor = getattr(p, cache)
    strides = list(tensor.strides)
    strides[dim] *= 2
    tensor.strides = tuple(strides)
    assert choose(p) == 4
