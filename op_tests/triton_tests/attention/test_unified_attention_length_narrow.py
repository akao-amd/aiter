# SPDX-License-Identifier: MIT
"""BRIEF.md v1 + Amendment1: bounded index scope and served BF16/FP8 capture parity."""

import importlib
from contextlib import nullcontext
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

from op_tests.triton_tests.attention.test_unified_attention_primary_split import (
    metadata_case,
    params as base_params,
)
from ow_bench import attention_length_narrow as bench
from ow_bench import attention_decode_sweep as sweep
from ow_bench.attention_bench_utils import make_large_case
from ow_bench.attention_decode_validation import make_edge_case, publish_edge_pages


def params():
    p = base_params()
    p.seqused_k = torch.empty((168,), dtype=torch.int64, device="meta")
    return p


def enable(monkeypatch, enabled=True):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "_UA_NARROW_DECODE_LENGTHS", enabled)


def test_default_off(monkeypatch):
    enable(monkeypatch, False)
    assert not ua._gfx1250_narrow_decode_lengths(params(), 64, 2)
    enable(monkeypatch)
    assert ua._gfx1250_narrow_decode_lengths(params(), 64, 2)


@pytest.mark.parametrize(
    "bound,expected",
    [(-1, False), (0, True), (1048576, True), (1048577, False), (2**31 - 1, False)],
)
def test_declared_length_bound(monkeypatch, bound, expected):
    enable(monkeypatch)
    p = params()
    p.max_seqlen_k = bound
    assert ua._gfx1250_narrow_decode_lengths(p, 64, 2) == expected


@pytest.mark.parametrize(
    "split,expected",
    [(1, False), (2, True), (4, True), (8, True), (16, True), (32, False)],
)
def test_split_bound(monkeypatch, split, expected):
    enable(monkeypatch)
    assert ua._gfx1250_narrow_decode_lengths(params(), 64, split) == expected


@pytest.mark.parametrize(
    "field,value",
    [
        ("all_decode", False),
        ("num_seqs", 167),
        ("num_query_heads", 64),
        ("num_kv_heads", 8),
        ("q_dtype", torch.bfloat16),
        ("kv_cache_dtype", torch.bfloat16),
        ("v_cache_dtype", torch.bfloat16),
        ("head_size", 128),
        ("head_size_v", 128),
        ("sliding_window", 128),
        ("softcap", 1.0),
        ("use_alibi_slopes", True),
        ("use_qq_bias", True),
        ("shuffled_kv_cache", True),
        ("block_size", 128),
    ],
)
def test_unsupported_scope(monkeypatch, field, value):
    enable(monkeypatch)
    p = params()
    setattr(p, field, value)
    assert not ua._gfx1250_narrow_decode_lengths(p, 64, 2)


@pytest.mark.parametrize("arch", ["gfx950", "gfx942", "gfx1250-strict"])
def test_other_arch(monkeypatch, arch):
    enable(monkeypatch)
    monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
    assert not ua._gfx1250_narrow_decode_lengths(params(), 64, 2)


def test_int32_metadata_and_non64_tile_keep_stock(monkeypatch):
    enable(monkeypatch)
    p = params()
    p.seqused_k = torch.empty((168,), dtype=torch.int32, device="meta")
    assert not ua._gfx1250_narrow_decode_lengths(p, 64, 2)
    assert not ua._gfx1250_narrow_decode_lengths(params(), 128, 2)


@pytest.mark.parametrize(
    "slots,live,capacity", [(168, 168, 32768), (48, 44, 131072), (8, 8, 1048576)]
)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("length_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("output_format", ["bf16", "fp8"])
@pytest.mark.parametrize("partial_return", [False, True])
def test_actual_public_dispatch(
    monkeypatch,
    slots,
    live,
    capacity,
    enabled,
    length_dtype,
    output_format,
    partial_return,
):
    enable(monkeypatch, enabled)
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    seen = []

    class MetadataKernel:
        def __getitem__(self, grid):
            def launch(**kwargs):
                split = kwargs["NUM_SEGMENTS_PER_SEQ"]
                assert grid == (2, slots, split)
                assert split > 0
                assert kwargs["NARROW_SEQ_LENS"] == (
                    enabled and length_dtype == torch.int64 and split in (2, 4, 8, 16)
                )
                assert kwargs["seq_lens_ptr"].dtype == length_dtype
                assert kwargs["segm_output_ptr"].shape == (live, 32, split, 64)
                assert kwargs["segm_output_ptr"].dtype == torch.float32
                seen.append("producer")

            return launch

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", MetadataKernel())

    def merge(p, *args, **kwargs):
        assert p.out.dtype == (e4m3_dtype if output_format == "fp8" else torch.bfloat16)
        assert (p.output_scale is not None) == (output_format == "fp8")
        seen.append("merge")

    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", merge)
    monkeypatch.setattr(ua, "_reduce_segments_triton", merge)
    call = metadata_case(slots, live, capacity, length_dtype)
    if output_format == "fp8":
        call.update(
            out=torch.empty((live, 32, 64), dtype=e4m3_dtype, device="meta"),
            output_scale=torch.empty((), dtype=torch.float32, device="meta"),
        )
    result = ua.unified_attention(**call, skip_reduce=partial_return)
    assert seen == (["producer"] if partial_return else ["producer", "merge"])
    if partial_return:
        assert isinstance(result, tuple) and result[0].dtype == torch.float32
    else:
        assert result is call["out"]


@pytest.mark.parametrize("output_format", ["bf16", "fp8"])
def test_benchmark_stears_actual_launch_without_recursion(monkeypatch, output_format):
    enable(monkeypatch)
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)

    class MetadataKernel:
        def __getitem__(self, grid):
            return lambda **kwargs: None

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", MetadataKernel())
    monkeypatch.setattr(ua, "_reduce_segments_kernel_gfx1250", MetadataKernel())
    call = metadata_case(168, 168, 32768, torch.int64)
    if output_format == "fp8":
        call.update(
            out=torch.empty((168, 32, 64), dtype=e4m3_dtype, device="meta"),
            output_scale=torch.empty((), dtype=torch.float32, device="meta"),
        )
    for row in bench.choices("tp2-32k"):
        observed = {}
        with bench.steer(ua, row, observed):
            ua.unified_attention(**call)
        bench.assert_launch(2, row, observed)
        actual = observed["harness:merge_launch"]["unique_launches"][0]
        assert actual["IS_FP8_OUT"] == (output_format == "fp8")


def pair_graphs(call):
    graphs = []
    for enabled in (False, True):
        row = dict(name="pair", producer="default", length_narrow=enabled)
        local = dict(call, out=torch.empty_like(call["out"]))
        observed = {}
        with bench.steer(ua, row, observed):
            ua.unified_attention(**local)
            graph, buffers = sweep.capture(
                lambda local=local: ua.unified_attention(**local), 3
            )
        split = observed["harness:producer_launch"]["unique_launches"][0][
            "NUM_SEGMENTS_PER_SEQ"
        ]
        bench.assert_launch(split, row, observed)
        graphs.append((graph, buffers, local))
    return graphs


def replay_parity(graphs):
    for graph, buffers, local in graphs:
        local["out"].fill_(float("nan"))
        graph.replay()
    torch.cuda.synchronize()
    stock, candidate = graphs[0][2]["out"], graphs[1][2]["out"]
    sweep.check(candidate, stock, atol=0, rtol=0, max_relative_rms=0.02)
    assert torch.isfinite(candidate.float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("output_format", ["bf16", "fp8"])
@pytest.mark.parametrize("length_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("score_factor,value_factor", [(0.125, 0.05), (4.0, 1.0)])
def test_served_shape_small_outputs_and_capture(
    output_format, length_dtype, score_factor, value_factor
):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 length-index experiment")
    call, lengths = make_large_case(168, 32768, e4m3_dtype, seq_lens_dtype=length_dtype)
    call["q"].copy_((call["q"].float() * score_factor).to(e4m3_dtype))
    call["v"].copy_((call["v"].float() * value_factor).to(e4m3_dtype))
    call = bench.output_case(call, output_format, 6)
    graphs = pair_graphs(call)
    replay_parity(graphs)
    call["q"].view(torch.uint8).bitwise_xor_(0x80)
    replay_parity(graphs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("use_sinks", [False, True])
@pytest.mark.parametrize("length_dtype", [torch.int32, torch.int64])
def test_large_poisoned_tail_capture(use_sinks, length_dtype):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 length-index experiment")
    result = bench.edge_correctness(
        ua,
        dict(
            name="edge",
            producer="default",
            length_narrow=True,
            stock_atol=0.0,
            stock_rtol=0.0,
        ),
        e4m3_dtype,
        sweep.load_attention_reference().ref_paged_attn,
        use_sinks=use_sinks,
        seq_lens_dtype=length_dtype,
    )
    assert result["status"] == "pass" and result["partial_scratch_poisoned"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("output_format", ["bf16", "fp8"])
def test_strided_edge_capture(output_format):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 length-index experiment")
    mappings = {}
    call, lengths = make_edge_case(
        8,
        2049,
        e4m3_dtype,
        edges=True,
        padded_slots=160,
        seq_lens_dtype=torch.int64,
        page_mappings=mappings,
    )
    call = bench.output_case(call, output_format, 6)
    call["out"] = torch.empty(
        (8, 2, 32, 64), dtype=call["out"].dtype, device=call["out"].device
    )[:, 0]
    sweep.validate_edge_pages(call, lengths)
    graphs = pair_graphs(call)
    replay_parity(graphs)
    call["q"].view(torch.uint8).bitwise_xor_(0x80)
    replay_parity(graphs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("output_format", ["bf16", "fp8"])
def test_backed_empty_rows_become_live_in_same_graph(output_format):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 length-index experiment")
    mappings = {}
    call, lengths = make_edge_case(
        8,
        2049,
        e4m3_dtype,
        edges=True,
        padded_slots=160,
        seq_lens_dtype=torch.int64,
        page_mappings=mappings,
    )
    q = torch.empty((168, 2, 32, 64), dtype=e4m3_dtype, device=call["q"].device)[:, 0]
    q.view(torch.uint8).fill_(0x7F)
    q[:8].copy_(call["q"])
    call.update(
        q=q,
        out=torch.empty((168, 32, 64), dtype=torch.bfloat16, device=q.device),
        cu_seqlens_q=torch.arange(169, dtype=torch.int32, device=q.device),
    )
    call = bench.output_case(call, output_format, 6)
    graphs = pair_graphs(call)
    for phase in range(2):
        if phase:
            lengths.append(65)
            mappings["table"][8].copy_(mappings["table"][0])
            publish_edge_pages(call, lengths, mappings["table"])
            q[8].copy_(q[0])
            call["seqused_k"][8] = 65
        sweep.validate_edge_pages(
            dict(call, q=q[: len(lengths)], out=call["out"][: len(lengths)]), lengths
        )
        replay_parity(graphs)
        candidate = graphs[1][2]["out"].float()
        assert torch.equal(
            candidate[len(lengths) :], torch.zeros_like(candidate[len(lengths) :])
        )
