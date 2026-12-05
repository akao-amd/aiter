# SPDX-License-Identifier: MIT
"""BRIEF.md v1 + Amendment1: whole-pool TDM scope and public dispatch."""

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


def metadata_case(slots=168, maximum=131136, rows=192, fp8out=False):
    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    q = tensor((slots, 32, 64), e4m3_dtype)
    cache = tensor((196608, 64, 4, 64), e4m3_dtype)
    scale = tensor((), torch.float32)
    return dict(
        q=q,
        k=cache,
        v=cache,
        out=tensor(q.shape, e4m3_dtype if fp8out else torch.bfloat16),
        seqused_k=tensor((slots,), torch.int64),
        cu_seqlens_q=tensor((slots + 1,), torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=maximum,
        block_table=tensor((rows, (maximum + 63) // 64), torch.int32),
        softmax_scale=0.125,
        softcap=0,
        causal=True,
        window_size=(-1, -1),
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
        sinks=tensor((32,), torch.bfloat16),
        output_scale=scale if fp8out else None,
        backend="gluon",
        equal_seqlen_q=True,
    )


def params(slots=168, maximum=131136, rows=192, fp8out=False):
    call = metadata_case(slots, maximum, rows, fp8out)
    p = SimpleNamespace(
        **{
            name: call[name]
            for name in (
                "q",
                "k",
                "v",
                "out",
                "seqused_k",
                "block_table",
                "q_descale",
                "k_descale",
                "v_descale",
                "output_scale",
                "sinks",
            )
        },
        all_decode=True,
        num_seqs=slots,
        num_tokens=slots,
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
        q_dtype=e4m3_dtype,
        kv_cache_dtype=e4m3_dtype,
        v_cache_dtype=e4m3_dtype,
        max_seqlen_q=1,
        max_seqlen_k=maximum,
        num_blocks=196608,
        num_2d_prgms=slots * 4,
        num_sms=96,
    )
    return p


@pytest.fixture
def gfx1250(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    monkeypatch.setattr(ua, "_UA_DECODE_2H", True)
    return monkeypatch


@pytest.mark.parametrize("slots,maximum", [(168, 131136), (48, 132160)])
@pytest.mark.parametrize("rows", [192, 256])
@pytest.mark.parametrize("split", [2, 8])
@pytest.mark.parametrize("fp8out", [False, True])
def test_supported_metadata(gfx1250, slots, maximum, rows, split, fp8out):
    p = params(slots, maximum, rows, fp8out)
    assert ua.decode_2h_tdm_supported(p, 64, split)
    for field in ("q_descale", "k_descale", "v_descale", "sinks"):
        setattr(p, field, None)
    assert ua.decode_2h_tdm_supported(p, 64, split)


@pytest.mark.parametrize(
    "field,value",
    [
        ("all_decode", False),
        ("num_seqs", 8),
        ("num_seqs", 176),
        ("max_seqlen_k", 0),
        ("max_seqlen_k", 132161),
        ("num_blocks", 0),
        ("num_blocks", 2**25),
        ("num_query_heads", 64),
        ("num_kv_heads", 8),
        ("num_queries_per_kv", 4),
        ("head_size", 128),
        ("head_size_v", 128),
        ("block_size", 128),
        ("q_dtype", torch.bfloat16),
        ("kv_cache_dtype", torch.bfloat16),
        ("v_cache_dtype", torch.bfloat16),
        ("shuffled_kv_cache", True),
        ("sliding_window", 127),
        ("softcap", 1),
        ("use_alibi_slopes", True),
        ("use_qq_bias", True),
    ],
)
def test_other_scope_falls_back(gfx1250, field, value):
    p = params()
    setattr(p, field, value)
    assert not ua.decode_2h_tdm_supported(p, 64, 2)


@pytest.mark.parametrize("tile,split", [(128, 2), (64, 1), (64, 4), (64, 9)])
def test_other_tile_split_falls_back(gfx1250, tile, split):
    assert not ua.decode_2h_tdm_supported(params(), tile, split)


@pytest.mark.parametrize("name", ["k", "v"])
@pytest.mark.parametrize(
    "kind",
    [
        "page-gap",
        "token-overlap",
        "token-unaligned",
        "token-too-wide",
        "inner-stride",
        "offset-unaligned",
    ],
)
def test_descriptor_strides_fall_back(gfx1250, name, kind):
    p = params()
    strides = list(getattr(p, name).stride())
    offset = 0
    if kind == "page-gap":
        strides[0] += 256
    elif kind == "token-overlap":
        strides[0], strides[1] = 64 * 128, 128
    elif kind == "token-unaligned":
        strides[0], strides[1] = 64 * 257, 257
    elif kind == "token-too-wide":
        strides[0], strides[1] = 64 * 528, 528
    elif kind == "inner-stride":
        strides[2] = 128
    else:
        offset = 1
    setattr(
        p,
        name,
        torch.empty_strided(
            (196608 + (offset > 0), 64, 4, 64), strides, dtype=e4m3_dtype, device="meta"
        ).as_strided((196608, 64, 4, 64), strides, offset),
    )
    assert not ua.decode_2h_tdm_supported(p, 64, 2)


@pytest.mark.parametrize("name", ["k", "v"])
def test_padded_token_stride_supported(gfx1250, name):
    p = params()
    setattr(
        p,
        name,
        torch.empty_strided(
            (196608, 64, 4, 64), (32768, 512, 64, 1), dtype=e4m3_dtype, device="meta"
        ),
    )
    assert ua.decode_2h_tdm_supported(p, 64, 2)


@pytest.mark.parametrize("name", ["k", "v"])
def test_external_base_alignment_falls_back(gfx1250, name):
    p = params()
    cache = getattr(p, name)
    with patch.object(torch.Tensor, "data_ptr", lambda self: 1 if self is cache else 0):
        assert not ua.decode_2h_tdm_supported(p, 64, 2)


@pytest.mark.parametrize(
    "kind",
    [
        "table-rows",
        "table-columns",
        "table-dtype",
        "table-stride",
        "length-shape",
        "length-dtype",
        "length-stride",
        "q-unbacked",
        "out-unbacked",
        "sink-shape",
        "sink-dtype",
        "sink-stride",
        "scale-shape",
        "scale-dtype",
    ],
)
def test_other_metadata_falls_back(gfx1250, kind):
    p = params()

    def tensor(shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device="meta")

    if kind == "table-rows":
        p.block_table = tensor((167, 2049))
    elif kind == "table-columns":
        p.block_table = tensor((192, 2048))
    elif kind == "table-dtype":
        p.block_table = tensor((192, 2049), torch.int64)
    elif kind == "table-stride":
        p.block_table = tensor((192, 4098))[:, ::2]
    elif kind == "length-shape":
        p.seqused_k = tensor((167,))
    elif kind == "length-dtype":
        p.seqused_k = tensor((168,), torch.float32)
    elif kind == "length-stride":
        p.seqused_k = tensor((336,))[::2]
    elif kind == "q-unbacked":
        p.q = p.q[:167]
    elif kind == "out-unbacked":
        p.out = p.out[:167]
    elif kind == "sink-shape":
        p.sinks = tensor((31,), torch.float32)
    elif kind == "sink-dtype":
        p.sinks = tensor((32,), torch.float16)
    elif kind == "sink-stride":
        p.sinks = tensor((64,), torch.bfloat16)[::2]
    elif kind == "scale-shape":
        p.q_descale = tensor((2,), torch.float32)
    else:
        p.k_descale = tensor((), torch.bfloat16)
    assert not ua.decode_2h_tdm_supported(p, 64, 2)


@pytest.mark.parametrize(
    "slots,maximum,split",
    [
        (168, 131136, 2),
        (48, 132160, 8),
        (168, 65, 2),
        (48, 65, 2),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fp8out", [False, True])
def test_public_dispatch_and_scratch(gfx1250, slots, maximum, split, enabled, fp8out):
    gfx1250.setattr(ua, "_UA_TDM_STAGED", enabled)
    records = []

    class Capture:
        def __init__(self, kind):
            self.kind = kind

        def __getitem__(self, grid):
            def launch(**kw):
                records.append(dict(kind=self.kind, grid=grid, kw=kw))

            return launch

    gfx1250.setattr(ua, "kernel_unified_attention_decode_2h", Capture("stock"))
    gfx1250.setattr(ua, "kernel_unified_attention_decode_2h_tdm", Capture("tdm"))

    def merge(p, partial, maximum, denominator, segments, tile, **kw):
        assert partial.shape == (slots, 32, split, 64)
        assert maximum.shape == denominator.shape == (slots, 32, split)
        assert partial.dtype == maximum.dtype == denominator.dtype == torch.float32
        assert p.output_scale is call["output_scale"]
        records.append(dict(kind="reduce", segments=segments, tile=tile))

    gfx1250.setattr(ua, "_reduce_segments_gfx1250", merge)
    call = metadata_case(slots, maximum, fp8out=fp8out)
    assert ua.unified_attention(**call) is call["out"]
    assert len(records) == 2
    producer = records[0]
    assert producer["kind"] == ("tdm" if enabled else "stock")
    assert producer["grid"] == (2, slots, split)
    assert producer["kw"]["NUM_SEGMENTS_PER_SEQ"] == split
    assert producer["kw"]["segm_output_ptr"].shape == (slots, 32, split, 64)
    if enabled:
        assert producer["kw"]["num_blocks"] == 196608
        assert producer["kw"]["NUM_BUFFERS"] == 2
        assert producer["kw"]["num_stages"] == 1
    else:
        assert producer["kw"]["num_stages"] == 3
    assert records[1] == dict(kind="reduce", segments=split, tile=64)


def test_other_arch_or_missing_module_falls_back(gfx1250):
    for arch in ("gfx950", "gfx1250-strict"):
        gfx1250.setattr(ua, "DEVICE_ARCH", arch)
        assert not ua.decode_2h_tdm_supported(params(), 64, 2)
    gfx1250.setattr(ua, "DEVICE_ARCH", "gfx1250")
    gfx1250.setattr(ua, "kernel_unified_attention_decode_2h_tdm", None)
    assert not ua.decode_2h_tdm_supported(params(), 64, 2)


def test_missing_optional_row_falls_back(gfx1250):
    original = ua.get_unified_attention_config

    def no_tdm_row(*args, **kw):
        config = original(*args, **kw)
        config.pop("TDM_STAGING", None)
        return config

    gfx1250.setattr(ua, "get_unified_attention_config", no_tdm_row)
    assert not ua.decode_2h_tdm_supported(params(), 64, 2)


@pytest.mark.parametrize("warps", [2, 4])
def test_tdm_multiple_waves_rejected_before_launch(gfx1250, warps):
    original = ua.get_unified_attention_config

    def wrong_wave_count(*args, **kw):
        config = original(*args, **kw)
        if args[0] == "attn_decode_2h":
            config["TDM_STAGING"] = dict(config["TDM_STAGING"], num_warps=warps)
        return config

    gfx1250.setattr(ua, "get_unified_attention_config", wrong_wave_count)
    gfx1250.setattr(ua, "_UA_TDM_STAGED", True)
    with pytest.raises(AssertionError, match="requires one wave"):
        ua.unified_attention(**dict(metadata_case(), skip_reduce=True))


def test_empty_stock_nan_bytes_and_positive_length_gate():
    from ow_bench.attention_tdm_staged import exact, parity

    active = torch.tensor([True, True, False, False])
    stock = torch.ones((4, 2, 3), dtype=torch.bfloat16)
    stock[~active] = float("nan")
    candidate = stock.clone()
    gate = parity(candidate, stock, active)
    assert gate["active_rows"] == gate["empty_rows"] == 2
    assert gate["empty_bytes_exact"] and gate["relative_rms"] == 0
    assert exact(candidate, stock, active)["exact"]
    for value, mask in ((float("nan"), active), (1.0078125, active), (0.0, ~active)):
        bad = candidate.clone()
        bad[mask] = value
        with pytest.raises(AssertionError):
            parity(bad, stock, active)
    bad = candidate.clone()
    bad.view(torch.uint8)[2, 0, 0] ^= 1
    with pytest.raises(AssertionError):
        parity(bad, stock, active)
    with pytest.raises(AssertionError):
        parity(candidate, stock, torch.ones_like(active))


def test_triton_backend_keeps_stock(gfx1250):
    gfx1250.setattr(ua, "_UA_TDM_STAGED", True)
    launches = []

    class Capture:
        def __getitem__(self, grid):
            def launch(**kw):
                launches.append((grid, kw))

            return launch

    gfx1250.setattr(ua, "kernel_unified_attention_decode_2h", Capture())
    gfx1250.setattr(ua, "kernel_unified_attention_decode_2h_tdm", None)
    call = metadata_case()
    call.update(backend="triton", skip_reduce=True)
    partial, maximum, denominator = ua.unified_attention(**call)
    assert len(launches) == 1 and launches[0][0] == (2, 168, 4)
    assert launches[0][1]["num_stages"] == 3
    assert partial.shape == (168, 32, 4, 64)
    assert maximum.shape == denominator.shape == (168, 32, 4)


def test_epilogue_keeps_stock(gfx1250):
    gfx1250.setattr(ua, "_UA_TDM_STAGED", True)
    launches = []

    class Capture:
        def __init__(self, role):
            self.role = role

        def __getitem__(self, grid):
            def launch(**kw):
                launches.append(self.role)

            return launch

    gfx1250.setattr(ua, "kernel_unified_attention_decode_2h", Capture("stock"))
    gfx1250.setattr(ua, "kernel_unified_attention_decode_2h_tdm", Capture("tdm"))
    call = metadata_case()
    gate = torch.empty((168, 2048), dtype=torch.bfloat16, device="meta")
    call["output_gate"] = gate

    def reduce(p, *args, **kw):
        assert kw["output_gate"] is gate
        launches.append("triton-reduce")

    gfx1250.setattr(ua, "_reduce_segments_triton", reduce)
    assert ua.unified_attention(**call) is call["out"]
    assert launches == ["stock", "triton-reduce"]


@pytest.mark.parametrize(
    "name,fmt",
    [
        ("edge-strided", "bf16"),
        ("edge-strided", "fp8-shift4"),
        ("edge-empty", "bf16"),
        ("edge-empty", "fp8-shift4"),
        ("edge-small-cancel", "bf16"),
        ("tp2-32k", "bf16"),
        ("tp2-32k", "fp8-shift4"),
        ("tp2-128k", "bf16"),
        ("tp2-128k", "fp8-shift4"),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="native gfx1250 required")
def test_gpu_tdm_served_and_content_replay(name, fmt):
    if ua.DEVICE_ARCH != "gfx1250":
        pytest.skip("gfx1250 TDM decode only")
    from ow_bench.attention_tdm_staged import (
        PRIMARY,
        SECONDARY,
        edge_specs,
        make_fixture,
        validate_fixture,
    )

    specs = {s.name: s for s in (PRIMARY, SECONDARY, *edge_specs())}
    with torch.no_grad():
        fixture = make_fixture(specs[name], fmt=fmt)
        result = validate_fixture(ua, fixture)
    assert result["status"] == "pass"
    assert result["eager"]["relative_rms"] <= 0.002
    assert result["graphs_exact"] and result["guards_intact"]
    assert all(row["fresh_exact"] for row in result["replays"])


@pytest.mark.parametrize("field", ["k", "v"])
@pytest.mark.parametrize("length", [1, 65])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="native gfx1250 required")
def test_gpu_nan_tail_transport_equivalence(field, length):
    if ua.DEVICE_ARCH != "gfx1250":
        pytest.skip("gfx1250 TDM decode only")
    from ow_bench.attention_tdm_staged import (
        Spec,
        active_mask,
        exact,
        make_fixture,
        parity,
        prelaunch,
        steer,
    )

    # Declared max65 keeps tile64 and the primary slot tier pins split2.
    spec = Spec("nan-tail", 168, 1, length, 65, 2048)
    with torch.no_grad():
        fixture = make_fixture(spec)
        call, active, records = fixture["call"], active_mask(fixture), []
        clean = {}
        for name, enabled in (("stock", False), ("tdm", True)):
            with steer(ua, enabled, spec, records):
                ua.unified_attention(**call)
            clean[name] = call["out"].clone()
        assert [r["role"] for r in records] == ["stock", "reduce", "tdm", "reduce"]
        parity(clean["tdm"], clean["stock"], active)
        page = int(fixture["table_cpu"][0, length // 64])
        call[field][page, length % 64 :].fill_(float("nan"))
        values = {}
        for name, enabled in (("stock", False), ("tdm", True)):
            with steer(ua, enabled, spec, records):
                ua.unified_attention(**call)
            values[name] = call["out"].clone()
        assert [r["role"] for r in records] == ["stock", "reduce", "tdm", "reduce"] * 2
        assert torch.equal(
            torch.isnan(values["tdm"].float()), torch.isnan(values["stock"].float())
        )
        if field == "k":
            exact(values["stock"], clean["stock"], active)
            exact(values["tdm"], clean["tdm"], active)
        else:
            assert bool(torch.isnan(values["stock"].float()[active]).all())
        assert torch.equal(
            values["tdm"].view(torch.uint8)[~active],
            values["stock"].view(torch.uint8)[~active],
        )
        prelaunch(fixture)
