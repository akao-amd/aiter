# SPDX-License-Identifier: MIT
"""BRIEF.md v1 + Amendment1: bounded SWA selector and public launch coverage."""

from contextlib import nullcontext
import importlib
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


def metadata_case(slots=168, maximum=32768, fp8out=False, length_dtype=torch.int64):
    def tensor(shape, dtype):
        return torch.empty(shape, device="meta", dtype=dtype)

    q = tensor((slots, 32, 64), e4m3_dtype)
    cache = tensor((200000, 64, 4, 64), e4m3_dtype)
    return dict(
        q=q,
        k=cache,
        v=cache,
        out=tensor(q.shape, e4m3_dtype if fp8out else torch.bfloat16),
        seqused_k=tensor((slots,), length_dtype),
        cu_seqlens_q=tensor((slots + 1,), torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=maximum,
        softmax_scale=0.125,
        causal=True,
        window_size=(126, 0),
        block_table=tensor((slots, (maximum + 63) // 64), torch.int32),
        softcap=0,
        sinks=tensor((32,), torch.float32),
        q_descale=tensor((), torch.float32),
        k_descale=tensor((), torch.float32),
        v_descale=tensor((), torch.float32),
        output_scale=tensor((), torch.float32) if fp8out else None,
        backend="gluon",
    )


def params(**changes):
    call = metadata_case()
    p = SimpleNamespace(
        **{
            name: call[name]
            for name in ("q", "k", "v", "out", "seqused_k", "block_table")
        },
        all_decode=True,
        spec_decode=False,
        max_seqlen_q=1,
        max_seqlen_k=32768,
        num_seqs=168,
        num_query_heads=32,
        num_kv_heads=4,
        num_queries_per_kv=8,
        head_size=64,
        head_size_v=64,
        block_size=64,
        sliding_window=127,
        causal=True,
        shuffled_kv_cache=False,
        use_alibi_slopes=False,
        use_qq_bias=False,
        softcap=0,
        q_dtype=e4m3_dtype,
        kv_cache_dtype=e4m3_dtype,
        v_cache_dtype=e4m3_dtype,
        num_blocks=200000,
    )
    for key, value in changes.items():
        setattr(p, key, value)
    return p


def choose(p, **changes):
    options = dict(tile=64, block_m=16, loop_variant=0, num_buffers=2)
    options.update(changes)
    return ua._gfx1250_swa_length_narrow(p, **options)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("maximum", [1, 63, 64, 65, 32768, 131072, 1048576])
def test_scope_and_bounded_maximum(monkeypatch, enabled, maximum):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_SWA_LENGTH_NARROW", enabled)
    p = params(max_seqlen_k=maximum)
    p.block_table = metadata_case(maximum=maximum)["block_table"]
    assert choose(p) is enabled


@pytest.mark.parametrize(
    "field,value",
    [
        ("all_decode", False),
        ("spec_decode", True),
        ("max_seqlen_q", 2),
        ("max_seqlen_k", 0),
        ("max_seqlen_k", -1),
        ("max_seqlen_k", 1048577),
        ("max_seqlen_k", 2**31 - 1),
        ("num_seqs", 8),
        ("num_seqs", 44),
        ("num_seqs", 167),
        ("num_query_heads", 64),
        ("num_kv_heads", 8),
        ("num_queries_per_kv", 4),
        ("head_size", 128),
        ("head_size_v", 128),
        ("block_size", 128),
        ("sliding_window", 0),
        ("sliding_window", 128),
        ("sliding_window", 2047),
        ("causal", False),
        ("shuffled_kv_cache", True),
        ("use_alibi_slopes", True),
        ("use_qq_bias", True),
        ("softcap", 1),
        ("q_dtype", torch.bfloat16),
        ("kv_cache_dtype", torch.bfloat16),
        ("v_cache_dtype", torch.bfloat16),
        ("num_blocks", 2**25),
    ],
)
def test_unsupported_call_keeps_stock(monkeypatch, field, value):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_SWA_LENGTH_NARROW", True)
    assert not choose(params(**{field: value}))


@pytest.mark.parametrize(
    "options",
    [
        dict(tile=128),
        dict(block_m=32),
        dict(loop_variant=1),
        dict(num_buffers=3),
        dict(output_gate=object()),
    ],
)
def test_other_launch_keeps_stock(monkeypatch, options):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_SWA_LENGTH_NARROW", True)
    assert not choose(params(), **options)


@pytest.mark.parametrize("arch", ["gfx950", "gfx942", "gfx1250-strict"])
def test_other_arch_keeps_stock(monkeypatch, arch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
    monkeypatch.setattr(ua, "_UA_SWA_LENGTH_NARROW", True)
    assert not choose(params())


@pytest.mark.parametrize("name", ["q", "out"])
@pytest.mark.parametrize(
    "kind", ["missing_rows", "head_stride", "channel_stride", "short_row"]
)
def test_unbacked_or_unsupported_rows_keep_stock(monkeypatch, name, kind):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_SWA_LENGTH_NARROW", True)
    p = params()
    shape, strides = (168, 32, 64), (2048, 64, 1)
    if kind == "missing_rows":
        shape = (167, 32, 64)
    else:
        strides = {
            "head_stride": (4096, 128, 1),
            "channel_stride": (4096, 128, 2),
            "short_row": (1024, 64, 1),
        }[kind]
    setattr(
        p,
        name,
        torch.empty_strided(
            shape, strides, device="meta", dtype=getattr(p, name).dtype
        ),
    )
    assert not choose(p)


@pytest.mark.parametrize(
    "kind",
    ["i32", "stride", "table_dtype", "table_width", "table_rows", "table_stride"],
)
def test_metadata_rejections(monkeypatch, kind):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_SWA_LENGTH_NARROW", True)
    p = params()
    if kind == "i32":
        p.seqused_k = torch.empty((168,), device="meta", dtype=torch.int32)
    elif kind == "stride":
        p.seqused_k = torch.empty_strided(
            (168,), (2,), device="meta", dtype=torch.int64
        )
    else:
        p.block_table = torch.empty_strided(
            (
                167 if kind == "table_rows" else 168,
                511 if kind == "table_width" else 512,
            ),
            (1024, 2) if kind == "table_stride" else (512, 1),
            device="meta",
            dtype=torch.int64 if kind == "table_dtype" else torch.int32,
        )
    assert not choose(p)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("slots,maximum", [(168, 32768), (48, 131072), (168, 1048576)])
@pytest.mark.parametrize("fp8out", [False, True])
@pytest.mark.parametrize("length_dtype", [torch.int32, torch.int64])
def test_public_wrapper_keeps_grid_buffers_and_scale(
    monkeypatch, enabled, slots, maximum, fp8out, length_dtype
):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_SWA_LENGTH_NARROW", enabled)
    call = metadata_case(slots, maximum, fp8out, length_dtype)
    records = []

    class Capture:
        def __getitem__(self, grid):
            def launch(**kwargs):
                records.append((tuple(grid), kwargs))

            return launch

    monkeypatch.setattr(ua, "_unified_attention_kernel_2d_gfx1250", Capture())
    result = ua.unified_attention(**call)
    assert result is call["out"] and len(records) == 1
    grid, launch = records[0]
    assert grid == (4, slots)
    assert launch["NARROW_SEQ_LEN"] is (enabled and length_dtype == torch.int64)
    assert (
        launch["TILE_SIZE"],
        launch["BLOCK_M"],
        launch["LOOP_VARIANT"],
        launch["NUM_BUFFERS"],
    ) == (64, 16, 0, 2)
    assert launch["seq_lens_ptr"] is call["seqused_k"]
    assert launch["query_ptr"] is call["q"] and launch["output_ptr"] is call["out"]
    assert launch["out_scale_ptr"] is call["output_scale"]
    assert launch["SLIDING_WINDOW"] == 127 and not launch["SHUFFLED_KV_CACHE"]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("slots,maximum", [(168, 131136), (48, 132160)])
@pytest.mark.parametrize("fp8out", [False, True])
def test_public_wrapper_uses_graph_tier_in_larger_page_table(
    monkeypatch, enabled, slots, maximum, fp8out
):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_SWA_LENGTH_NARROW", enabled)
    call = metadata_case(slots, maximum, fp8out)
    call["block_table"] = torch.empty(
        (192, maximum // 64), device="meta", dtype=torch.int32
    )
    records = []

    class Capture:
        def __getitem__(self, grid):
            def launch(**kwargs):
                records.append((tuple(grid), kwargs))

            return launch

    monkeypatch.setattr(ua, "_unified_attention_kernel_2d_gfx1250", Capture())
    result = ua.unified_attention(**call)
    assert result is call["out"] and len(records) == 1
    grid, launch = records[0]
    assert grid == (4, slots)
    assert launch["NARROW_SEQ_LEN"] is enabled
    assert launch["block_tables_ptr"] is call["block_table"]
    assert launch["seq_lens_ptr"] is call["seqused_k"]
    assert launch["query_ptr"] is call["q"] and launch["output_ptr"] is call["out"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU required")
@pytest.mark.parametrize("slots", [48, 168])
@pytest.mark.parametrize("fp8out", [False, True])
@pytest.mark.parametrize("sinks", [False, True])
@pytest.mark.parametrize("input_std", [1.0, 0.0625])
def test_gpu_served_window_edges_and_replay(slots, fp8out, sinks, input_std):
    from ow_bench.attention_swa_length import make_fixture, validate

    fixture = make_fixture(
        slots,
        14,
        2049,
        edges=True,
        fp8out=fp8out,
        sinks=sinks,
        strided=True,
        input_std=input_std,
    )
    record = validate(ua, fixture, "narrow")
    assert record["status"] == "pass" and record["restored_exact"]
    assert record["initial_capture_exact"] and record["eager"]["relative_rms"] == 0
    assert len(record["content_replays"]) == 3 and len(record["length_replays"]) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU required")
@pytest.mark.parametrize("nonunit", [False, True])
def test_gpu_stock_sink_contract_diagnostic(nonunit):
    from ow_bench.attention_swa_length import stock_sink_diagnostic

    record = stock_sink_diagnostic(ua, nonunit=nonunit)
    assert record["status"] == "pass" and record["diagnostic_only"]
    assert record["known_stock_deviation"] is nonunit
    assert record["mathematical_reference_repo_tolerance"] is (not nonunit)
    assert record["candidate_stock"]["relative_rms"] == 0
