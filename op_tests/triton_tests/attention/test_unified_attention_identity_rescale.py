# SPDX-License-Identifier: MIT
"""BRIEF.md v1 + Amendment1: check identity-rescale dispatch and preserve split geometry."""

import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import aiter

if aiter.AITER_TRITON_ONLY:
    from aiter.jit import core as _jit_core  # noqa: F401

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
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "_UA_SKIP_IDENTITY_RESCALE", True)


def test_default_off_and_supported_shape(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "_UA_SKIP_IDENTITY_RESCALE", False)
    assert not ua._gfx1250_skip_identity_rescale(params(), 4)
    enable(monkeypatch)
    for slots, capacity in ((168, 32768), (48, 131072), (8, 1048576)):
        p = params()
        p.num_seqs, p.max_seqlen_k = slots, capacity
        assert ua._gfx1250_skip_identity_rescale(p, 4)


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
def test_unsupported_calls_keep_stock_tile(monkeypatch, field, value):
    enable(monkeypatch)
    p = params()
    setattr(p, field, value)
    assert not ua._gfx1250_skip_identity_rescale(p, 4)


@pytest.mark.parametrize(
    "cache,dim", [("q", 2), ("k", 2), ("k", 3), ("v", 2), ("v", 3)]
)
def test_unsupported_strides_keep_stock_tile(monkeypatch, cache, dim):
    enable(monkeypatch)
    p = params()
    tensor = getattr(p, cache)
    strides = list(tensor.strides)
    strides[dim] *= 2
    tensor.strides = tuple(strides)
    assert not ua._gfx1250_skip_identity_rescale(p, 4)


def test_other_arch_and_single_segment_keep_stock_tile(monkeypatch):
    enable(monkeypatch)
    for arch in ("gfx950", "gfx942", "gfx1250-strict"):
        monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
        assert not ua._gfx1250_skip_identity_rescale(params(), 4)
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    assert not ua._gfx1250_skip_identity_rescale(params(), 1)


def test_replay_restores_live_pages_and_rejects_unprovisioned_growth(monkeypatch):
    from ow_bench import attention_identity_rescale as bench

    def make_cpu_case(*args, **kwargs):
        table = torch.arange(168 * 33, dtype=torch.int32, device="cpu").reshape(168, 33)
        cache = torch.empty((6000, 64, 4, 64), dtype=e4m3_dtype, device="meta")
        return dict(
            q=torch.empty((8, 32, 64), dtype=e4m3_dtype, device="cpu"),
            out=torch.empty((8, 32, 64), dtype=torch.bfloat16, device="cpu"),
            k=cache,
            v=cache,
            block_table=table,
            seqused_k=torch.zeros(168, dtype=torch.int64, device="cpu"),
        ), [2049, 65, 64, 1, 129, 128, 7, 1024]

    monkeypatch.setattr(bench, "make_large_case", make_cpu_case)
    mappings = {}
    call, lengths = bench.make_edge_case(
        8, 2049, e4m3_dtype, edges=True, page_mappings=mappings
    )
    bench.sweep.validate_edge_pages(call, lengths)
    assert int(call["block_table"][1, 1]) == -1
    lengths[1], lengths[2] = 65, 64
    call["seqused_k"][1:3] = torch.tensor([65, 64], device="cpu")
    with pytest.raises(AssertionError, match="unprovisioned live KV page"):
        bench.sweep.validate_edge_pages(call, lengths)
    bench.publish_edge_pages(call, lengths, mappings["table"])
    bench.sweep.validate_edge_pages(call, lengths)
    assert int(call["block_table"][1, 1]) == int(mappings["table"][1, 1])
    assert int(call["block_table"][2, 1]) == -1
    assert torch.all(call["block_table"][8:] == -1)
    call["block_table"][1, 1] = call["k"].shape[0]
    with pytest.raises(AssertionError, match="unprovisioned live KV page"):
        bench.sweep.validate_edge_pages(call, lengths)

    observed = []

    def checked_phase(ua, row, call, lengths, reference, phase, launch, configs=None):
        bench.sweep.validate_edge_pages(call, lengths)
        observed.append((phase, tuple(lengths[1:3])))
        launch()
        return dict(status="pass")

    monkeypatch.setattr(bench.sweep, "edge_phase", checked_phase)
    monkeypatch.setattr(
        bench.sweep,
        "capture",
        lambda call, warmup: (SimpleNamespace(replay=lambda: None), None),
    )
    monkeypatch.setattr(bench, "steer", lambda *args: nullcontext())
    result = bench.edge_correctness(
        SimpleNamespace(unified_attention=lambda **kwargs: kwargs["out"]),
        dict(name="cpu-fixture", producer="default"),
        e4m3_dtype,
        None,
    )
    assert result["status"] == "pass"
    assert observed == [
        ("eager_combined", (63, 65)),
        ("replay_tails_64_65_q_sign_flip", (64, 65)),
        ("replay_tails_65_64_q_sign_flip", (65, 64)),
    ]


@pytest.mark.parametrize(
    "slots,live,capacity,segments", [(168, 168, 32768, 4), (48, 44, 131072, 8)]
)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("primary_split", [False, True])
@pytest.mark.parametrize("seq_lens_dtype", [torch.int64, torch.int32])
def test_public_wrapper_launch_keeps_wide_cache_addresses(
    monkeypatch, slots, live, capacity, segments, enabled, primary_split, seq_lens_dtype
):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", primary_split)
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_SKIP_IDENTITY_RESCALE", enabled)
    seen = []
    effective_segments = 2 if primary_split and slots == 168 else segments

    class NoGpuKernel:
        def __getitem__(self, grid):
            def launch(**kwargs):
                assert tuple(grid) == (2, slots, effective_segments)
                assert kwargs["SKIP_IDENTITY_RESCALE"] == enabled
                assert kwargs["seq_lens_ptr"].dtype == seq_lens_dtype
                for name in ("key_cache_ptr", "value_cache_ptr"):
                    cache = kwargs[name]
                    assert cache.numel() * cache.element_size() > (1 << 31)
                    assert cache.stride() == (16384, 256, 64, 1)
                assert kwargs["segm_output_ptr"].shape == (
                    live,
                    32,
                    effective_segments,
                    64,
                )
                seen.append(kwargs)

            return launch

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", NoGpuKernel())

    def merge(*args, **kwargs):
        assert args[5] == 64
        assert args[4] == effective_segments
        seen.append("merge")

    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", merge)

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
    assert len(seen) == 2 and seen[-1] == "merge"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("use_sinks", [True, False])
@pytest.mark.parametrize("stages", [2, 3])
def test_large_cache_odd_pages_and_poisoned_capture(use_sinks, stages):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 two-page experiment")
    from ow_bench import attention_decode_sweep as sweep
    from ow_bench import attention_identity_rescale as bench

    result = bench.edge_correctness(
        ua,
        dict(
            name="identity_rescale",
            producer="default",
            skip_identity_rescale=True,
            stages=stages,
            warps=1,
            stock_atol=0.0,
            stock_rtol=0.0,
        ),
        e4m3_dtype,
        sweep.load_attention_reference().ref_paged_attn,
        use_sinks=use_sinks,
    )
    assert result["status"] == "pass", result
    assert result["partial_scratch_poisoned"]
    assert result["reserved_page_zero_nan"]
    for phase in result["phases"]:
        assert phase["gates"]["candidate_vs_stock"]["status"] == "pass", phase
        assert phase["gates"]["candidate_vs_stock"]["max_abs"] == 0.0, phase


@pytest.mark.parametrize("point", ["tp2-32k", "tp2-128k"])
def test_benchmark_observes_effective_split_and_merge(monkeypatch, point):
    from ow_bench import attention_identity_rescale as bench

    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)

    class MetadataKernel:
        def __getitem__(self, grid):
            return lambda **kwargs: None

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", MetadataKernel())
    monkeypatch.setattr(ua, "_reduce_segments_kernel_gfx1250", MetadataKernel())
    slots, live, capacity, split = (
        (168, 168, 32768, 2) if point == "tp2-32k" else (48, 44, 131072, 8)
    )

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    q = tensor((live, 32, 64), e4m3_dtype)
    k = tensor((200000, 64, 4, 64), e4m3_dtype)
    for row in bench.choices(point):
        observed = {}
        with bench.steer(ua, row, observed):
            ua.unified_attention(
                q=q,
                k=k,
                v=k,
                out=tensor(q.shape, torch.bfloat16),
                cu_seqlens_q=tensor((slots + 1,), torch.int32),
                max_seqlen_q=1,
                seqused_k=tensor((slots,), torch.int64),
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
        bench.assert_launch(split, row, observed)
