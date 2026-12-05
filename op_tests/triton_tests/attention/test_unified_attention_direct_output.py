# SPDX-License-Identifier: MIT
"""BRIEF.md v1 + Amendment1: check direct BF16 decode dispatch, padding bounds and fallback."""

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
    def __init__(self, shape, strides, dtype=None):
        self.shape, self.strides, self.dtype = shape, strides, dtype

    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]


def params():
    return SimpleNamespace(
        all_decode=True,
        num_seqs=168,
        num_tokens=168,
        out=TensorMetadata((168, 32, 64), (2048, 64, 1), torch.bfloat16),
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
        max_seqlen_q=1,
        num_blocks=200000,
        num_sms=96,
        num_2d_prgms=672,
    )


def enable(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_DIRECT", True)


def test_default_off_and_supported_shape(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_DIRECT", False)
    assert not ua._gfx1250_primary_decode_direct(
        params(), "gluon", ua._unified_attention_decode_2h, 64, 2
    )
    enable(monkeypatch)
    for slots, capacity in ((168, 32768), (48, 131072), (8, 1048576)):
        p = params()
        p.num_seqs, p.max_seqlen_k = slots, capacity
        assert ua._gfx1250_primary_decode_direct(
            p, "gluon", ua._unified_attention_decode_2h, 64, 2
        ) == (slots == 168)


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
    assert not ua._gfx1250_primary_decode_direct(
        p, "gluon", ua._unified_attention_decode_2h, 64, 2
    )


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
    assert not ua._gfx1250_primary_decode_direct(
        p, "gluon", ua._unified_attention_decode_2h, 64, 2
    )


def test_other_arch_and_single_segment_keep_stock_tile(monkeypatch):
    enable(monkeypatch)
    for arch in ("gfx950", "gfx942", "gfx1250-strict"):
        monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
        assert not ua._gfx1250_primary_decode_direct(
            params(), "gluon", ua._unified_attention_decode_2h, 64, 2
        )
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    assert not ua._gfx1250_primary_decode_direct(
        params(), "gluon", ua._unified_attention_decode_2h, 64, 1
    )
    assert not ua._gfx1250_primary_decode_direct(
        params(), "gluon", ua._unified_attention_decode_2h, 64, 4
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float8_e4m3fn])
def test_fp8_and_other_outputs_keep_split_decode(monkeypatch, dtype):
    enable(monkeypatch)
    p = params()
    p.out.dtype = dtype
    assert not ua._gfx1250_primary_decode_direct(
        p, "gluon", ua._unified_attention_decode_2h, 64, 2
    )


@pytest.mark.parametrize(
    "change", ["stride", "shape", "tokens", "backend", "producer", "table"]
)
def test_direct_output_contract_rejects_unsupported_calls(monkeypatch, change):
    enable(monkeypatch)
    p = params()
    backend, producer = "gluon", ua._unified_attention_decode_2h
    if change == "stride":
        p.out.strides = (4096, 128, 2)
    elif change == "shape":
        p.out.shape = (169, 32, 64)
    elif change == "tokens":
        p.num_tokens = 169
    elif change == "backend":
        backend = "triton"
    elif change == "producer":
        producer = ua._unified_attention_3d_triton
    elif change == "table":
        monkeypatch.setattr(
            ua, "get_unified_attention_config", lambda *args, **kwargs: {}
        )
    assert not ua._gfx1250_primary_decode_direct(p, backend, producer, 64, 2)


def test_replay_restores_live_pages_and_rejects_unprovisioned_growth(monkeypatch):
    from ow_bench import attention_direct_output as bench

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
@pytest.mark.parametrize("partial_return", [False, True])
def test_public_wrapper_launch_keeps_wide_cache_addresses(
    monkeypatch,
    slots,
    live,
    capacity,
    segments,
    enabled,
    primary_split,
    seq_lens_dtype,
    partial_return,
):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", primary_split)
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_DIRECT", enabled)
    seen = []
    direct = enabled and primary_split and slots == 168 and not partial_return
    effective_segments = (
        1 if direct else (2 if primary_split and slots == 168 else segments)
    )

    class NoGpuKernel:
        def __getitem__(self, grid):
            def launch(**kwargs):
                assert tuple(grid) == (2, slots, effective_segments)
                assert kwargs["OUTPUT_DIRECT"] == direct
                assert kwargs["INTERNAL_SEGMENTS"] == (2 if direct else 1)
                assert kwargs["NUM_OUTPUT_TOKENS"] == (live if direct else 0)
                assert kwargs["output_stride_0"] == (2048 if direct else 0)
                assert kwargs["output_stride_1"] == (64 if direct else 0)
                assert kwargs["seq_lens_ptr"].dtype == seq_lens_dtype
                for name in ("key_cache_ptr", "value_cache_ptr"):
                    cache = kwargs[name]
                    assert cache.numel() * cache.element_size() > (1 << 31)
                    assert cache.stride() == (16384, 256, 64, 1)
                if direct:
                    assert kwargs["segm_output_ptr"].shape == (live, 32, 64)
                    assert kwargs["segm_output_ptr"].dtype == torch.bfloat16
                    assert (
                        kwargs["segm_max_ptr"] is None
                        and kwargs["segm_expsum_ptr"] is None
                    )
                else:
                    assert kwargs["segm_output_ptr"].shape == (
                        live,
                        32,
                        effective_segments,
                        64,
                    )
                    assert kwargs["segm_output_ptr"].dtype == torch.float32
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
    result = ua.unified_attention(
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
        skip_reduce=partial_return,
    )
    if partial_return:
        assert isinstance(result, tuple) and len(result) == 3
        assert result[0].shape == (live, 32, effective_segments, 64)
        assert result[1].shape == result[2].shape == (live, 32, effective_segments)
    else:
        assert result is out
    assert len(seen) == (1 if direct or partial_return else 2)
    if not direct and not partial_return:
        assert seen[-1] == "merge"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("use_sinks", [True, False])
@pytest.mark.parametrize("seq_lens_dtype", [torch.int32, torch.int64])
def test_large_cache_odd_pages_and_poisoned_capture(use_sinks, seq_lens_dtype):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 direct-output experiment")
    from ow_bench import attention_decode_sweep as sweep
    from ow_bench import attention_direct_output as bench

    result = bench.edge_correctness(
        ua,
        dict(
            name="direct_output",
            producer="default",
            direct_output=True,
            candidate_fp8_p=True,
            stock_atol=0.015,
            stock_rtol=0.01,
        ),
        e4m3_dtype,
        sweep.load_attention_reference().ref_paged_attn,
        use_sinks=use_sinks,
        seq_lens_dtype=seq_lens_dtype,
    )
    assert result["status"] == "pass", result
    assert result["buffers_poisoned"]
    assert not result["partial_scratch_poisoned"]
    assert result["reserved_page_zero_nan"]
    for phase in result["phases"]:
        assert phase["gates"]["candidate_vs_stock"]["status"] == "pass", phase
        assert phase["gates"]["candidate_vs_fp8_p"]["status"] == "pass", phase
        bench.assert_launch(
            2, dict(direct_output=True), phase["candidate_launch_configs"]
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("seq_lens_dtype", [torch.int32, torch.int64])
def test_backed_empty_rows_become_live_in_same_graph(seq_lens_dtype):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 direct-output experiment")
    from ow_bench import attention_direct_output as bench
    from ow_bench import attention_decode_sweep as sweep

    mappings = {}
    call, lengths = bench.make_edge_case(
        8,
        2049,
        e4m3_dtype,
        edges=True,
        padded_slots=160,
        seq_lens_dtype=seq_lens_dtype,
        page_mappings=mappings,
    )
    original_q = call["q"]
    q = torch.empty((168, 2, 32, 64), dtype=e4m3_dtype, device=original_q.device)[:, 0]
    q.view(torch.uint8).fill_(0x7F)
    q[:8].copy_(original_q)
    out = torch.empty((168, 2, 32, 64), dtype=torch.bfloat16, device=q.device)[:, 0]
    call.update(
        q=q,
        out=out,
        cu_seqlens_q=torch.arange(169, dtype=torch.int32, device=q.device),
    )
    row = dict(name="backed-empty", producer="default", direct_output=True)
    observed = {}

    def check_active_pages():
        sweep.validate_edge_pages(
            dict(call, q=q[: len(lengths)], out=out[: len(lengths)]), lengths
        )

    def check_outputs():
        torch.cuda.synchronize()
        reference = sweep.reference_fp8_p(call, lengths, 2, 64)
        sweep.check(out[: len(lengths)], reference)
        assert torch.equal(out[len(lengths) :], torch.zeros_like(out[len(lengths) :]))
        assert torch.isfinite(out).all()

    check_active_pages()
    with bench.steer(ua, row, observed):
        ua.unified_attention(**call)
        check_outputs()
        graph, buffers = sweep.capture(lambda: ua.unified_attention(**call), 3)
    bench.assert_launch(2, row, observed)
    out.fill_(float("nan"))
    graph.replay()
    check_outputs()

    # Provision the next row before publishing its nonzero length.
    lengths.append(65)
    mappings["table"][8].copy_(mappings["table"][0])
    bench.publish_edge_pages(call, lengths, mappings["table"])
    q[8].copy_(q[0])
    call["seqused_k"][8] = 65
    check_active_pages()
    out.fill_(float("nan"))
    graph.replay()
    check_outputs()
    del graph, buffers


@pytest.mark.parametrize("point", ["tp2-32k", "tp2-128k"])
def test_benchmark_observes_effective_split_and_merge(monkeypatch, point):
    from ow_bench import attention_direct_output as bench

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


@pytest.mark.parametrize("epilogue", [False, True])
def test_public_strided_output_and_epilogue_contract(monkeypatch, epilogue):
    enable(monkeypatch)
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    seen = []

    class MetadataKernel:
        def __getitem__(self, grid):
            def launch(**kwargs):
                assert grid == (2, 168, 2 if epilogue else 1)
                assert kwargs["OUTPUT_DIRECT"] is (not epilogue)
                if not epilogue:
                    assert kwargs["output_stride_0"] == 4096
                    assert kwargs["output_stride_1"] == 64
                seen.append("producer")

            return launch

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", MetadataKernel())

    def merge(*args, **kwargs):
        assert epilogue and args[4] == 2 and args[5] == 64
        assert kwargs["output_gate"] is not None
        seen.append("merge")

    monkeypatch.setattr(ua, "_reduce_segments_triton", merge)
    q = torch.empty((168, 32, 64), dtype=e4m3_dtype, device="meta")
    out = torch.empty((168, 2, 32, 64), dtype=torch.bfloat16, device="meta")[:, 0]
    cache = torch.empty((200000, 64, 4, 64), dtype=e4m3_dtype, device="meta")
    gate = (
        torch.empty((168, 2048), dtype=torch.bfloat16, device="meta")
        if epilogue
        else None
    )
    result = ua.unified_attention(
        q=q,
        k=cache,
        v=cache,
        out=out,
        cu_seqlens_q=torch.empty((169,), dtype=torch.int32, device="meta"),
        seqused_k=torch.empty((168,), dtype=torch.int64, device="meta"),
        block_table=torch.empty((168, 512), dtype=torch.int32, device="meta"),
        max_seqlen_q=1,
        max_seqlen_k=32768,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        backend="gluon",
        equal_seqlen_q=True,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        output_gate=gate,
    )
    assert result is out
    assert seen == (["producer", "merge"] if epilogue else ["producer"])


@pytest.mark.parametrize("point", ["tp2-32k", "tp2-128k"])
def test_edge_metadata_matches_real_point(monkeypatch, point):
    from ow_bench import attention_direct_output as bench

    padded = 160 if point == "tp2-32k" else 40
    seen = {}

    def graph_correctness(*args, **kwargs):
        seen.update(kwargs)
        return dict(status="pass")

    monkeypatch.setattr(bench, "graph_correctness", graph_correctness)
    result = bench.edge_correctness(
        ua, bench.choices(point)[1], e4m3_dtype, None, padded_slots=padded
    )
    assert seen["padded_slots"] == padded
    assert result["buffers_poisoned"]
    assert result["partial_scratch_poisoned"] == (point == "tp2-128k")


@pytest.mark.parametrize("offset,passes", [(0.0, True), (0.001, True), (0.01, False)])
def test_served_rms_gate_catches_diffuse_error(offset, passes):
    from ow_bench.attention_decode_sweep import check

    expected = torch.full((8, 32, 64), 0.1, dtype=torch.float32, device="cpu")
    actual = expected + offset
    # All these errors pass the absolute/relative element tolerance; the
    # aggregate gate rejects the 10% RMS case, including near-zero outputs.
    check(actual, expected)
    if passes:
        result = check(actual, expected, max_relative_rms=0.02)
        assert result["relative_rms"] <= 0.02
    else:
        with pytest.raises(AssertionError, match="'status': 'fail'"):
            check(actual, expected, max_relative_rms=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("seq_lens_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("score_factor", [0.125, 4.0])
@pytest.mark.parametrize("value_factor", [0.05, 1.0])
def test_served_shape_small_and_cancelling_outputs(
    seq_lens_dtype, score_factor, value_factor
):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 direct-output experiment")
    from ow_bench import attention_direct_output as bench
    from ow_bench.attention_bench_utils import storage_record

    call, lengths = bench.make_large_case(
        168, 32768, e4m3_dtype, seq_lens_dtype=seq_lens_dtype
    )
    # The factory shares its scale tensor. Replace each scale separately.
    call["q_descale"] = torch.tensor(
        [score_factor / 16], dtype=torch.float32, device=call["q"].device
    )
    call["v_descale"] = torch.tensor(
        [value_factor / 16], dtype=torch.float32, device=call["q"].device
    )
    storage = storage_record(call)
    assert storage["bytes_per_kv_tensor"] > 2**31
    assert storage["max_live_page_offset_bytes"] > 2**31
    bench.sweep.validate_edge_pages(call, lengths)
    graphs, outputs, observed = {}, {}, {}
    buffers = []
    for name, direct in (("stock", False), ("direct", True)):
        outputs[name] = torch.empty_like(call["out"])
        local_call = dict(call, out=outputs[name])
        row = dict(name=name, producer="default", direct_output=direct)
        observed[name] = {}
        with bench.steer(ua, row, observed[name]):
            graph, held = bench.capture(
                lambda kwargs=local_call: ua.unified_attention(**kwargs), 3
            )
        graphs[name] = graph
        buffers.append(held)
        bench.assert_launch(2, row, observed[name])

    for flip in (False, True):
        if flip:
            call["q"].copy_((-call["q"].float()).to(e4m3_dtype))
        for name in ("stock", "direct"):
            outputs[name].fill_(float("nan"))
            graphs[name].replay()
        torch.cuda.synchronize()
        stats = bench.check(outputs["direct"], outputs["stock"], max_relative_rms=0.02)
        assert stats["status"] == "pass", stats
        assert torch.isfinite(outputs["direct"]).all(), stats
