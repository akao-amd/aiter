# SPDX-License-Identifier: MIT
"""opt_weekend BRIEF.md v1 + Amendment1: fixed KV stride scope and replay gates."""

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
    """Tensor metadata only; the CPU scope tests do not allocate GPU storage."""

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
        k=TensorMetadata((196608, 64, 4, 64), (16384, 256, 64, 1)),
        v=TensorMetadata((196608, 64, 4, 64), (16384, 256, 64, 1)),
        max_seqlen_q=1,
        max_seqlen_k=32768,
        num_tokens=168,
        num_sms=96,
        num_2d_prgms=672,
        sinks=None,
        block_table=None,
        seqused_k=None,
        softmax_scale=0.125,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )


def test_default_off_and_supported_shape(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_STATIC_KV_STRIDES", False)
    assert not ua._gfx1250_static_kv_strides_enabled(params(), 64, 4)
    monkeypatch.setattr(ua, "_UA_STATIC_KV_STRIDES", True)
    for slots, splits in ((168, 4), (48, 8), (10, 16)):
        p = params()
        p.num_seqs = slots
        assert ua._gfx1250_static_kv_strides_enabled(p, 64, splits)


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
def test_unsupported_calls_do_not_specialize(monkeypatch, field, value):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_STATIC_KV_STRIDES", True)
    p = params()
    setattr(p, field, value)
    assert not ua._gfx1250_static_kv_strides_enabled(p, 64, 4)


@pytest.mark.parametrize(
    "cache,dim,value",
    [
        ("k", 0, 32768),
        ("k", 1, 512),
        ("k", 2, 128),
        ("k", 3, 2),
        ("v", 0, 32768),
        ("v", 1, 512),
        ("v", 2, 128),
        ("v", 3, 2),
        ("q", 2, 2),
    ],
)
def test_noncontiguous_cache_rejected(monkeypatch, cache, dim, value):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "_UA_STATIC_KV_STRIDES", True)
    p = params()
    tensor = getattr(p, cache)
    strides = list(tensor.strides)
    strides[dim] = value
    tensor.strides = tuple(strides)
    assert not ua._gfx1250_static_kv_strides_enabled(p, 64, 4)


def test_arch_tile_and_single_segment_rejected(monkeypatch):
    monkeypatch.setattr(ua, "_UA_STATIC_KV_STRIDES", True)
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx950")
    assert not ua._gfx1250_static_kv_strides_enabled(params(), 64, 4)
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    assert not ua._gfx1250_static_kv_strides_enabled(params(), 128, 4)
    assert not ua._gfx1250_static_kv_strides_enabled(params(), 64, 1)


def test_wrapper_passes_real_selection(monkeypatch):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    p = params()
    p.block_table = TensorMetadata((168, 512), (512, 1))
    seen = []

    class CaptureLaunch:
        def __getitem__(self, grid):
            def launch(**kwargs):
                seen.append((grid, kwargs))

            return launch

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", CaptureLaunch())
    for enabled in (False, True):
        monkeypatch.setattr(ua, "_UA_STATIC_KV_STRIDES", enabled)
        ua._unified_attention_decode_2h(p, None, None, None, 4, 64)
        grid, kwargs = seen[-1]
        assert grid == (2, 168, 4)
        assert kwargs["STATIC_KV_STRIDES"] == enabled
        assert kwargs["stride_k_cache_0"] == kwargs["stride_v_cache_0"] == 16384
        assert kwargs["stride_k_cache_1"] == kwargs["stride_v_cache_1"] == 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="controller GPU request")
@pytest.mark.parametrize("use_sinks", [True, False])
def test_static_strides_high_address_and_graph_replay(monkeypatch, use_sinks):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 fixed stride experiment")
    from ow_bench import attention_decode_sweep as sweep
    from ow_bench.attention_static_strides import make_large_case, steer

    ref = sweep.load_attention_reference().ref_paged_attn
    monkeypatch.setattr(sweep, "make_case", make_large_case)
    monkeypatch.setattr(sweep, "steer", steer)
    result = sweep.graph_correctness(
        ua,
        dict(
            name="static-default",
            producer="default",
            static_strides=True,
            stock_atol=1e-4,
        ),
        e4m3_dtype,
        ref,
        use_sinks=use_sinks,
    )
    assert result["status"] == "pass", result
    assert result["sinks"] == use_sinks
    for phase in result["phases"]:
        launch = phase["candidate_launch_configs"]["harness:producer_launch"]
        assert launch["calls"] > 0
        assert all(row["STATIC_KV_STRIDES"] for row in launch["unique_launches"])
