# SPDX-License-Identifier: MIT
"""Opt-in primary decode split: scope, scratch and graph checks."""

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
        max_seqlen_q=1,
        max_seqlen_k=32768,
        num_tokens=168,
        num_sms=96,
        num_2d_prgms=672,
    )


def choose(p, *, backend="gluon", producer=None, tile=64, segments=4):
    return ua._gfx1250_primary_decode_split(
        p, backend, producer or ua._unified_attention_decode_2h, tile, segments
    )


def metadata_case(slots, live, capacity, seq_lens_dtype=torch.int32):
    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    q = tensor((live, 32, 64), e4m3_dtype)
    k = tensor((200000, 64, 4, 64), e4m3_dtype)
    return dict(
        q=q,
        k=k,
        v=k,
        out=tensor(q.shape, torch.bfloat16),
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
        ("output_scale", object()),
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
    assert choose(params(), producer=ua._unified_attention_3d_triton) == 4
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


@pytest.mark.parametrize(
    "slots,live,capacity", [(168, 168, 32768), (168, 8, 1048576), (48, 44, 131072)]
)
@pytest.mark.parametrize("enabled", [False, True])
def test_public_wrapper_scratch_and_merge(monkeypatch, slots, live, capacity, enabled):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", enabled)
    from ow_bench.attention_primary_split import LaunchAudit, assert_audit

    observed = {}

    class NoGpuKernel:
        def __getitem__(self, grid):
            return lambda **kwargs: None

    monkeypatch.setattr(
        ua,
        "kernel_unified_attention_decode_2h",
        LaunchAudit(NoGpuKernel(), dict(primary_split=enabled), observed),
    )

    def merge(p, partial, maximum, denominator, split, tile, **kwargs):
        assert partial.shape == (live, 32, split, 64)
        assert maximum.shape == denominator.shape == (live, 32, split)
        observed["harness:reduce_launch"] = dict(segments=split)

    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", merge)

    kwargs = metadata_case(slots, live, capacity)
    result = ua.unified_attention(**kwargs)
    assert result is kwargs["out"]
    assert_audit(observed, slots, enabled)


@pytest.mark.parametrize("slots,live,capacity", [(168, 168, 32768), (48, 44, 131072)])
@pytest.mark.parametrize("use_sinks", [True, False])
@pytest.mark.parametrize("seq_lens_dtype", [torch.int64, torch.int32])
def test_real_preflight_replay_stock_scope(
    monkeypatch, slots, live, capacity, use_sinks, seq_lens_dtype
):
    """Exercise benchmark audit scopes without GPU execution or numerical claims."""
    from ow_bench import attention_primary_split as preflight

    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", False)
    grids = []

    class NoGpuKernel:
        def __getitem__(self, grid):
            def launch(**kwargs):
                grids.append(tuple(grid))

            return launch

    kernel = NoGpuKernel()
    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", kernel)
    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", lambda *args, **kwargs: None)
    kwargs = metadata_case(slots, live, capacity, seq_lens_dtype)
    kwargs["sinks"] = (
        torch.empty((32,), dtype=torch.float32, device="meta") if use_sinks else None
    )
    monkeypatch.setattr(preflight.sweep, "make_case", lambda *args, **kw: (kwargs, []))
    monkeypatch.setattr(
        preflight.sweep, "reference", lambda kw, *args: torch.empty_like(kw["out"])
    )
    monkeypatch.setattr(preflight.sweep, "check", lambda *args, **kw: {})

    def capture(call, warmup):
        call()
        return SimpleNamespace(replay=call), []

    monkeypatch.setattr(preflight.sweep, "capture", capture)
    records = preflight.validate_real(
        ua,
        slots=slots,
        live=live,
        context=capacity,
        use_sinks=use_sinks,
        ref=None,
        seq_lens_dtype=seq_lens_dtype,
    )
    assert len(records) == 2
    stock = preflight.expected_split(slots, False)
    candidate = preflight.expected_split(slots, True)
    assert grids == [(2, slots, stock)] * 4 + [(2, slots, candidate)] * 3 + [
        (2, slots, stock)
    ]
    for enabled, row in zip((False, True), records):
        preflight.assert_audit(row["launch_configs"], slots, enabled)
        preflight.assert_audit(row["replay_stock_launch_configs"], slots, False)
    assert ua.kernel_unified_attention_decode_2h is kernel
    assert not ua._UA_PRIMARY_DECODE_SPLIT


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("use_sinks", [True, False])
def test_primary_split_edges_and_capture(monkeypatch, use_sinks):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 split experiment")
    from ow_bench.attention_primary_split import validate_edges
    from ow_bench.attention_decode_sweep import load_attention_reference

    result = validate_edges(
        ua,
        enabled=True,
        use_sinks=use_sinks,
        ref=load_attention_reference().ref_paged_attn,
    )
    assert result["status"] == "pass", result


def _decode_case(seq_lens, out_dtype, output_scale, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = len(seq_lens)
    cap = max(seq_lens)
    pages_per_seq = (cap + 63) // 64
    num_pages = n * pages_per_seq + 3
    q = (torch.randn(n, 32, 64, device="cuda", generator=g) * 2).to(e4m3_dtype)
    k = (torch.randn(num_pages, 64, 4, 64, device="cuda", generator=g) * 2).to(e4m3_dtype)
    v = (torch.randn(num_pages, 64, 4, 64, device="cuda", generator=g) * 2).to(e4m3_dtype)
    block_table = torch.randperm(num_pages, device="cuda", generator=g)[: n * pages_per_seq]
    block_table = block_table.view(n, pages_per_seq).to(torch.int32)
    out = torch.empty(n, 32, 64, dtype=out_dtype, device="cuda")
    return dict(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=torch.arange(n + 1, dtype=torch.int32, device="cuda"),
        max_seqlen_q=1,
        seqused_k=torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        max_seqlen_k=cap,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0,
        q_descale=torch.tensor([1.0], device="cuda"),
        k_descale=torch.tensor([0.5], device="cuda"),
        v_descale=torch.tensor([0.5], device="cuda"),
        sinks=torch.randn(32, device="cuda", generator=g),
        output_scale=output_scale,
        backend="gluon",
    )


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, e4m3_dtype])
@pytest.mark.parametrize("primary", [True, False])
def test_decode_2h_fused_reduce_matches_reduce_launch(monkeypatch, out_dtype, primary):
    """AITER_UA_DECODE_2H_FUSED_REDUCE: the last-arriving segment's merge equals the gluon reduce launch, incl.
    sequences with one active segment, FP8 output with output_scale, and graph replays (the arrival counters
    re-arm themselves). The two merges' FP32 contraction may differ by one output rounding step on a few
    elements (measured: 0-1.5e-5 of the outputs, one BF16 step); anything more is a bug."""
    if not torch.cuda.is_available() or arch_info.get_arch() not in ("gfx1250",):
        pytest.skip("gfx1250 decode_2h producer")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", primary)
    seq_lens = [int(x) for x in torch.randint(1, 4096, (168,), generator=torch.Generator().manual_seed(3))]
    seq_lens[:4] = [1, 63, 64, 65]  # one active segment / boundary cases
    seq_lens[-5:] = [0] * 5  # graph padding: the fused merge writes zeros (the reduce launch writes NaN there)
    scale = torch.tensor([0.02], device="cuda") if out_dtype == e4m3_dtype else None
    case = _decode_case(seq_lens, out_dtype, scale)
    case["out"].fill_(float("nan"))
    reduces = []
    real = ua._reduce_segments_gfx1250

    def spy(*a, **kw):
        reduces.append(a[4])
        return real(*a, **kw)

    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", spy)
    monkeypatch.setattr(ua, "_UA_DECODE_2H_FUSED_REDUCE", False)
    ref = ua.unified_attention(**case).clone()
    assert len(reduces) == 1 and reduces[0] > 1, reduces  # the stock path: split producer + reduce launch
    ref = ref[:-5]
    monkeypatch.setattr(ua, "_UA_DECODE_2H_FUSED_REDUCE", True)
    case["out"].fill_(float("nan"))
    got = ua.unified_attention(**case).clone()
    assert not got[-5:].float().any() and not got.float().isnan().any()
    full = got
    got = got[:-5]
    assert len(reduces) == 1, reduces  # fused: no reduce launch

    def same(a, b):
        step = 2.0**-7 if out_dtype == torch.bfloat16 else 2.0**-3
        diff = a.float() != b.float()
        rel = (a.float() - b.float()).abs() / b.float().abs().clamp(min=1e-6)
        return diff.float().mean().item() <= 1e-3 and bool((rel[diff] <= step * 1.01).all())

    assert same(got, ref)
    got = full
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ua.unified_attention(**case)
    for i in range(1000):  # the counters re-arm on every replay; a missed re-arm shows as a wrong output
        if i % 100 == 0:
            case["out"].fill_(float("nan"))
        graph.replay()
        if i % 100 == 99:
            torch.cuda.synchronize()
            assert torch.equal(case["out"].view(torch.uint8), got.view(torch.uint8)), i
