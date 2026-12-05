# SPDX-License-Identifier: MIT
"""BRIEF.md v1 + Amendment1: bound narrow indices and preserve wide KV addresses."""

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
        output_scale=None,
        q_dtype=e4m3_dtype,
        kv_cache_dtype=e4m3_dtype,
        v_cache_dtype=e4m3_dtype,
        q=TensorMetadata((168, 32, 64), (2048, 64, 1)),
        k=TensorMetadata((200000, 64, 4, 64), (16384, 256, 64, 1)),
        v=TensorMetadata((200000, 64, 4, 64), (16384, 256, 64, 1)),
        max_seqlen_k=32768,
    )


def enable(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_DECODE_SEQ32", True)


def test_default_off_and_supported_shape(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_DECODE_SEQ32", False)
    assert not ua._gfx1250_decode_seq32(params(), 4)
    enable(monkeypatch)
    for slots, capacity in ((168, 32768), (48, 131072), (8, 1048576)):
        p = params()
        p.num_seqs, p.max_seqlen_k = slots, capacity
        assert ua._gfx1250_decode_seq32(p, 4)


@pytest.mark.parametrize(
    "field,value",
    [
        ("all_decode", False),
        ("num_seqs", 65536),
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
        ("output_scale", object()),
        ("q_dtype", torch.bfloat16),
        ("kv_cache_dtype", torch.bfloat16),
        ("v_cache_dtype", torch.bfloat16),
    ],
)
def test_unsupported_calls_keep_wide_indices(monkeypatch, field, value):
    enable(monkeypatch)
    p = params()
    setattr(p, field, value)
    assert not ua._gfx1250_decode_seq32(p, 4)


@pytest.mark.parametrize(
    "cache,dim", [("q", 2), ("k", 2), ("k", 3), ("v", 2), ("v", 3)]
)
def test_unsupported_strides_keep_wide_indices(monkeypatch, cache, dim):
    enable(monkeypatch)
    p = params()
    tensor = getattr(p, cache)
    strides = list(tensor.strides)
    strides[dim] *= 2
    tensor.strides = tuple(strides)
    assert not ua._gfx1250_decode_seq32(p, 4)


def test_other_arch_and_single_segment_keep_wide_indices(monkeypatch):
    enable(monkeypatch)
    for arch in ("gfx950", "gfx942", "gfx1250-strict"):
        monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
        assert not ua._gfx1250_decode_seq32(params(), 4)
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    assert not ua._gfx1250_decode_seq32(params(), 1)


@pytest.mark.parametrize("segments", [2, 4, 8, 16, 128, 1 << 20])
def test_integer_bound_includes_split_rounding(monkeypatch, segments):
    enable(monkeypatch)
    p = params()
    p.max_seqlen_k = (1 << 31) - 1 - segments * 64
    assert ua._gfx1250_decode_seq32(p, segments)
    p.max_seqlen_k += 1
    assert not ua._gfx1250_decode_seq32(p, segments)
    p.max_seqlen_k = -1
    assert not ua._gfx1250_decode_seq32(p, segments)


def test_tile_arithmetic_stays_within_signed_int32():
    limit = (1 << 31) - 1
    for segments in (2, 4, 8, 16, 128, 1 << 20):
        maximum = limit - segments * 64
        for length in (0, 1, 63, 64, 65, 32768, 131072, 1048576, maximum - 1, maximum):
            denominator = segments * 64
            assert 0 <= length + denominator - 1 <= limit
            tiles_per_segment = (length + denominator - 1) // denominator
            num_tiles = (length + 63) // 64
            # The last split has the largest arithmetic, even if it exits early.
            for segment in (0, segments - 1):
                start = segment * tiles_per_segment
                assert 0 <= start * 64 <= limit
                end = min(start + tiles_per_segment, num_tiles)
                assert 0 <= end * 64 <= limit
                if start < end:
                    assert (end - 1) * 64 + 63 <= limit


@pytest.mark.parametrize(
    "slots,live,capacity,segments", [(168, 168, 32768, 4), (48, 44, 131072, 8)]
)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("seq_lens_dtype", [torch.int64, torch.int32])
def test_public_wrapper_launch_keeps_wide_cache_addresses(
    monkeypatch, slots, live, capacity, segments, enabled, seq_lens_dtype
):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_DECODE_SEQ32", enabled)
    seen = []

    class NoGpuKernel:
        def __getitem__(self, grid):
            def launch(**kwargs):
                assert tuple(grid) == (2, slots, segments)
                assert kwargs["SEQ_LEN_I32"] == enabled
                assert kwargs["seq_lens_ptr"].dtype == seq_lens_dtype
                for name in ("key_cache_ptr", "value_cache_ptr"):
                    cache = kwargs[name]
                    assert cache.numel() * cache.element_size() > (1 << 31)
                    assert cache.stride() == (16384, 256, 64, 1)
                assert kwargs["segm_output_ptr"].shape == (live, 32, segments, 64)
                seen.append(kwargs)

            return launch

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", NoGpuKernel())
    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", lambda *args, **kwargs: None)

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    q = tensor((live, 32, 64), e4m3_dtype)
    k = tensor((200000, 64, 4, 64), e4m3_dtype)
    out = tensor(q.shape, torch.bfloat16)
    assert (
        ua.unified_attention(
            q=q,
            k=k,
            v=k,
            out=out,
            cu_seqlens_q=tensor((slots + 1,), torch.int32),
            max_seqlen_q=1,
            seqused_k=tensor((slots,), seq_lens_dtype),
            max_seqlen_k=capacity,
            softmax_scale=0.125,
            causal=True,
            window_size=(-1, -1),
            block_table=tensor((slots, capacity // 64), torch.int32),
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            backend="gluon",
            equal_seqlen_q=True,
        )
        is out
    )
    assert len(seen) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("use_sinks", [True, False])
def test_large_cache_edges_and_capture(monkeypatch, use_sinks):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 sequence-index experiment")
    from ow_bench import attention_decode_sweep as sweep
    from ow_bench import attention_seq32 as bench
    from ow_bench.attention_bench_utils import make_large_case

    with patch.object(sweep, "make_case", make_large_case), patch.object(
        sweep, "steer", bench.steer
    ):
        result = sweep.graph_correctness(
            ua,
            dict(
                name="seq32",
                producer="default",
                seq32=True,
                stock_atol=0.0,
                stock_rtol=0.0,
            ),
            e4m3_dtype,
            sweep.load_attention_reference().ref_paged_attn,
            use_sinks=use_sinks,
            padded_slots=160,
            seq_lens_dtype=torch.int64,
        )
    assert result["status"] == "pass", result
    for phase in result["phases"]:
        assert phase["gates"]["candidate_vs_stock"]["max_abs"] == 0
