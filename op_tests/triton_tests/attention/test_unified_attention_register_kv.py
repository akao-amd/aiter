"""BRIEF.md v1 + Amendment1: scope, public dispatch, high-address and replay gates."""

import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import aiter  # noqa: F401
from aiter.ops.triton.utils._triton import arch_info

with (
    patch.object(arch_info, "get_arch", return_value="gfx1250")
    if not torch.cuda.is_available()
    else nullcontext()
):
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")


class Metadata:
    def __init__(self, shape, dtype):
        self.tensor = torch.empty(shape, dtype=dtype, device="meta")
        self.device = torch.device("cuda", 0)

    def __getattr__(self, name):
        return getattr(self.tensor, name)

    def __len__(self):
        return len(self.tensor)


def metadata_case(slots=168, live=168, shuffled=True):
    q = Metadata((live, 32, 64), ua.e4m3_dtype)
    k = Metadata(
        (196608, 4, 4, 64, 16) if shuffled else (196608, 64, 4, 64), ua.e4m3_dtype
    )
    return dict(
        q=q,
        k=k,
        v=k,
        out=Metadata(q.shape, torch.bfloat16),
        cu_seqlens_q=Metadata((slots + 1,), torch.int32),
        max_seqlen_q=1,
        seqused_k=Metadata((slots,), torch.int64),
        max_seqlen_k=32768 if slots == 168 else 131072,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        block_table=Metadata((slots, 2048), torch.int32),
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        shuffled_kv_cache=shuffled,
        backend="gluon",
        equal_seqlen_q=True,
    )


def scope_params():
    call = metadata_case()
    return SimpleNamespace(
        **call,
        all_decode=True,
        num_seqs=168,
        num_tokens=168,
        num_query_heads=32,
        num_kv_heads=4,
        num_queries_per_kv=8,
        head_size=64,
        head_size_v=64,
        block_size=64,
        num_blocks=196608,
        sliding_window=0,
        use_alibi_slopes=False,
        use_qq_bias=False,
        q_scales=None,
        q_dtype=ua.e4m3_dtype,
        kv_cache_dtype=ua.e4m3_dtype,
        v_cache_dtype=ua.e4m3_dtype,
        output_scale=None,
        sinks=None
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("all_decode", False),
        ("num_seqs", 8),
        ("num_seqs", 44),
        ("num_tokens", 0),
        ("num_tokens", 169),
        ("num_query_heads", 64),
        ("num_kv_heads", 8),
        ("num_queries_per_kv", 4),
        ("head_size", 128),
        ("head_size_v", 128),
        ("block_size", 128),
        ("shuffled_kv_cache", False),
        ("sliding_window", 128),
        ("softcap", 1),
        ("use_alibi_slopes", True),
        ("use_qq_bias", True),
        ("q_scales", object()),
        ("q_dtype", torch.bfloat16),
        ("kv_cache_dtype", torch.bfloat16),
        ("v_cache_dtype", torch.bfloat16),
        ("max_seqlen_k", 1048577),
        ("q_descale", object()),
        ("output_scale", object()),
        ("sinks", Metadata((32,), torch.bfloat16)),
        ("out", Metadata((168, 32, 64), torch.float32)),
        ("seqused_k", Metadata((168,), torch.float32)),
        ("block_table", Metadata((168, 2048), torch.int64)),
    ],
)
def test_scope_rejections(monkeypatch, field, value):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    params = scope_params()
    assert ua.decode_2h_register_kv_supported(params, 64, 2)
    setattr(params, field, value)
    assert not ua.decode_2h_register_kv_supported(params, 64, 2)


def test_arch_tile_and_split_rejections(monkeypatch):
    params = scope_params()
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    for tile, split in ((128, 2), (64, 1), (64, 16)):
        assert not ua.decode_2h_register_kv_supported(params, tile, split)
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx950")
    assert not ua.decode_2h_register_kv_supported(params, 64, 2)


@pytest.mark.parametrize("slots,live", [(168, 168), (168, 8), (48, 44), (48, 8)])
@pytest.mark.parametrize("register", [False, True])
def test_public_dispatch_keeps_stock_split_and_scratch(
    monkeypatch, slots, live, register
):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "IS_DEVICE_ARCH_GFX12", True)
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_REGISTER_KV", register)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    case = metadata_case(slots, live, register)
    launches, reductions = [], []
    original_empty = torch.empty

    def empty(*args, **kwargs):
        kwargs["device"] = "meta"
        return original_empty(*args, **kwargs)

    class Recorder:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(**kwargs):
                launches.append((self.name, tuple(grid), kwargs))

            return launch

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", Recorder("stock"))
    monkeypatch.setattr(
        ua, "kernel_unified_attention_decode_2h_register_kv", Recorder("register")
    )

    def reduce(params, output, maxima, sums, split, tile, **kwargs):
        reductions.append((params, output, maxima, sums, split, tile))

    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", reduce)
    ua.unified_attention(**case)
    assert len(launches) == len(reductions) == 1
    name, grid, args = launches[0]
    split = 2 if slots == 168 else 8
    assert name == ("register" if register else "stock")
    assert grid == (2, live if register else slots, split)
    assert args["segm_output_ptr"].shape == (live, 32, split, 64)
    assert args["segm_output_ptr"].dtype == torch.float32
    assert args["num_stages"] == (1 if register else 3)
    if register:
        assert args["K_WIDTH"] == 8 and not args["EARLY_V"]
    assert reductions[0][-2:] == (split, 64)
    assert reductions[0][0].shuffled_kv_cache == register


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Controller GPU required")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "fp8,shift", [(False, 4), (True, 2), (True, 3), (True, 4), (True, 5)]
)
def test_gpu_odd_page_and_replay(dtype, fp8, shift):
    from ow_bench.attention_register_kv import make_fixture, validate_fixture

    fixture = make_fixture(
        168, 8, 2049, edges=True, dtype=dtype, output_fp8=fp8, output_shift=shift
    )
    record = validate_fixture(ua, fixture)
    assert record["status"] == "pass" and record["odd_page_length_replay"]
