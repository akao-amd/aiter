"""BRIEF.md v1 + Amendment1: stock layout cache-policy scope and public launches."""

import pytest
import torch
from contextlib import contextmanager
from types import SimpleNamespace

import aiter  # noqa: F401

if __package__:
    from op_tests.triton_tests.attention.test_unified_attention_primary_split import (
        metadata_case,
        params,
        ua,
    )
else:
    from test_unified_attention_primary_split import metadata_case, params, ua


@pytest.mark.parametrize(
    "field,value",
    [
        ("all_decode", False),
        ("num_seqs", 8),
        ("num_seqs", 44),
        ("num_seqs", 167),
        ("num_tokens", 0),
        ("num_tokens", 169),
        ("max_seqlen_k", 0),
        ("max_seqlen_k", 131073),
        ("num_query_heads", 64),
        ("num_kv_heads", 8),
        ("q_dtype", torch.bfloat16),
        ("head_size", 128),
        ("head_size_v", 128),
        ("block_size", 128),
        ("shuffled_kv_cache", True),
        ("sliding_window", 127),
        ("softcap", 1.0),
        ("use_alibi_slopes", True),
        ("use_qq_bias", True),
    ],
)
def test_policy_scope_rejects_unsupported_inputs(monkeypatch, field, value):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    p = params()
    assert ua.decode_2h_cache_policy_supported(p, 64, 2)
    setattr(p, field, value)
    assert not ua.decode_2h_cache_policy_supported(p, 64, 2)


@pytest.mark.parametrize(
    "arch,tile,split",
    [
        ("gfx950", 64, 2),
        ("gfx1250-strict", 64, 2),
        ("gfx1250", 128, 2),
        ("gfx1250", 64, 1),
    ],
)
def test_policy_arch_tile_split_rejections(monkeypatch, arch, tile, split):
    monkeypatch.setattr(ua, "DEVICE_ARCH", arch)
    assert not ua.decode_2h_cache_policy_supported(params(), tile, split)


@pytest.mark.parametrize("policy", ["stock", "k-cache", "v-cache", "kv-cache"])
@pytest.mark.parametrize(
    "slots,live,capacity",
    [(168, 168, 32768), (168, 8, 2049), (48, 44, 131072), (48, 8, 2049)],
)
@pytest.mark.parametrize("fp8_output", [False, True])
def test_public_policy_preserves_stock_grid_partials_and_reduce(
    monkeypatch, policy, slots, live, capacity, fp8_output
):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua.arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    monkeypatch.setattr(ua, "_UA_DECODE_CACHE_POLICY", policy)
    launches, merges = [], []

    class Kernel:
        def __getitem__(self, grid):
            return lambda **kwargs: launches.append((tuple(grid), kwargs))

    def reduce(p, partial, maximum, denominator, split, tile, **kwargs):
        assert partial.dtype == maximum.dtype == denominator.dtype == torch.float32
        assert partial.shape == (live, 32, split, 64)
        assert maximum.shape == denominator.shape == (live, 32, split)
        assert p.output_scale is not None if fp8_output else p.output_scale is None
        merges.append((split, tile, p.out.dtype))

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", Kernel())
    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", reduce)
    call = metadata_case(slots, live, capacity, torch.int64)
    if fp8_output:
        call["out"] = torch.empty(call["q"].shape, dtype=ua.e4m3_dtype, device="meta")
        call["output_scale"] = torch.empty((1,), dtype=torch.float32, device="meta")
    assert ua.unified_attention(**call) is call["out"]
    assert len(launches) == len(merges) == 1
    grid, kwargs = launches[0]
    split = 2 if slots == 168 else 8
    assert grid == (2, slots, split)
    assert kwargs["NUM_SEGMENTS_PER_SEQ"] == split
    assert kwargs["segm_output_ptr"].dtype == torch.float32
    assert (
        kwargs["key_cache_ptr"] is call["k"] and kwargs["value_cache_ptr"] is call["v"]
    )
    assert not {"CACHE_VARIANTS", "PRIMARY_DECODE_SPLIT"} & kwargs.keys()
    p = params()
    row = ua.get_unified_attention_config("attn_decode_2h", p, backend="triton")[
        "CACHE_VARIANTS"
    ][policy]
    for key, value in row.items():
        assert kwargs[key] == value
    assert merges[0] == (split, 64, call["out"].dtype)


def test_policy_loader_defaults_stay_stock(monkeypatch):
    monkeypatch.setattr(ua.arch_info, "get_arch", lambda: "gfx1250")
    first = ua.get_unified_attention_config(
        "attn_decode_2h", params(), backend="triton"
    )
    first["CACHE_VARIANTS"]["kv-cache"]["K_CACHE_MODIFIER"] = "invalid"
    second = ua.get_unified_attention_config(
        "attn_decode_2h", params(), backend="triton"
    )
    assert second["K_CACHE_MODIFIER"] == second["V_CACHE_MODIFIER"] == ".cg"
    assert second["CACHE_VARIANTS"]["kv-cache"]["K_CACHE_MODIFIER"] == ".ca"


@pytest.mark.parametrize("case", ["bf16_q", "small_slots", "tp1_heads", "long_context"])
def test_public_unsupported_shape_keeps_cg(monkeypatch, case):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua.arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    monkeypatch.setattr(ua, "_UA_DECODE_CACHE_POLICY", "kv-cache")
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda **kwargs: launches.append(kwargs)

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", Kernel())
    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", lambda *args, **kwargs: None)
    monkeypatch.setattr(ua, "_reduce_segments_triton", lambda *args, **kwargs: None)
    slots, capacity = (8 if case == "small_slots" else 168), (
        131073 if case == "long_context" else 32768
    )
    call = metadata_case(slots, slots, capacity)
    if case in ("bf16_q", "tp1_heads"):
        heads = 64 if case == "tp1_heads" else 32
        call["q"] = torch.empty(
            (slots, heads, 64),
            dtype=torch.bfloat16 if case == "bf16_q" else ua.e4m3_dtype,
            device="meta",
        )
        call["out"] = torch.empty(call["q"].shape, dtype=torch.bfloat16, device="meta")
        if case == "tp1_heads":
            call["k"] = torch.empty(
                (200000, 64, 8, 64), dtype=ua.e4m3_dtype, device="meta"
            )
            call["v"] = call["k"]
    ua.unified_attention(**call)
    assert len(launches) == 1
    assert launches[0]["K_CACHE_MODIFIER"] == launches[0]["V_CACHE_MODIFIER"] == ".cg"


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize(
    "fault",
    [None, "stock_asymmetric", "candidate_error", "stale", "weak", "eager_raises"],
)
def test_content_replay_rejects_stale_output_and_restores_bytes(
    monkeypatch, fp8, fault
):
    from ow_bench import attention_stock_cache_policy as bench
    from ow_bench.attention_cache_replay import content_replay

    fixture = dict(
        call=dict(
            k=torch.full((4,), 0.5, dtype=torch.float8_e4m3fn, device="cpu"),
            v=torch.full((4,), 1.0, dtype=torch.float8_e4m3fn, device="cpu"),
            out=torch.empty(
                (4,), dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16, device="cpu"
            ),
        )
    )
    originals = {
        name: fixture["call"][name].view(torch.uint8).clone() for name in ("k", "v")
    }
    fake = SimpleNamespace(e4m3_dtype=torch.float8_e4m3fn)
    state = dict(capturing=False, replaying=False, variant="stock")

    def attention(k, v, out):
        kval, vval = k.float().mean().item(), v.float().mean().item()
        if (
            fault == "eager_raises"
            and not state["capturing"]
            and not state["replaying"]
            and kval < 0
        ):
            raise RuntimeError("Synthetic eager failure after K mutation")
        if fault == "weak":
            kval = 0.5
        if fault == "stale" and state["replaying"]:
            kval, vval = 0.5, 1.0
        value = (kval + 1) * vval
        if fault == "stock_asymmetric" and vval < 0:
            value += 0.25 if fp8 else 0.015625
        if fault == "candidate_error" and state["variant"] == "kv-cache" and vval < 0:
            value += 0.25
        out.fill_(value)

    @contextmanager
    def steer(_ua, variant, observed):
        observed.update(producer=[dict(variant=variant)], reduce=[dict()])
        previous = state["variant"]
        state["variant"] = variant
        try:
            yield
        finally:
            state["variant"] = previous

    def kwargs_for(fixture, candidate, *, out):
        return dict(k=fixture["call"]["k"], v=fixture["call"]["v"], out=out)

    def capture(work, warmup):
        assert warmup == 3
        state["capturing"] = True
        work()
        state["capturing"] = False

        class Graph:
            def replay(self):
                state["replaying"] = True
                work()
                state["replaying"] = False

        return Graph(), []

    fake.unified_attention = attention
    backend = SimpleNamespace(
        prelaunch_guard=lambda fixture: None,
        kwargs_for=kwargs_for,
        parity=bench.parity,
        sweep=SimpleNamespace(capture=capture),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    if fault in (None, "stock_asymmetric"):
        result = content_replay(
            fake,
            fixture,
            "kv-cache",
            backend=backend,
            steer=steer,
            flip_pool_sign=bench.flip_pool_sign,
        )
        assert result["status"] == "pass" and [p["pool"] for p in result["phases"]] == [
            "k",
            "v",
        ]
        assert all(
            p["restored_replay_exact"]
            and p["replay_vs_fresh_exact"]
            and p["candidate_stock_bytes_exact"]
            for p in result["phases"]
        )
        assert result["oracle"] == "same-input-fresh-stock"
        assert result["phases"][1]["v_stock_negation_exact"] is (fault is None)
    else:
        with pytest.raises((AssertionError, RuntimeError)):
            content_replay(
                fake,
                fixture,
                "kv-cache",
                backend=backend,
                steer=steer,
                flip_pool_sign=bench.flip_pool_sign,
            )
    for name in ("k", "v"):
        assert torch.equal(fixture["call"][name].view(torch.uint8), originals[name])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Controller GPU required")
@pytest.mark.parametrize("policy", ["stock-control", "k-cache", "v-cache", "kv-cache"])
@pytest.mark.parametrize("fp8", [False, True])
def test_gpu_stock_policy_edge_and_content_replay(policy, fp8):
    from ow_bench import attention_stock_cache_policy as bench

    fixture = bench.make_fixture(
        168, 8, 2049, edges=True, dtype=torch.int64, output_fp8=fp8
    )
    record = bench.validate(ua, fixture, policy)
    assert record["status"] == record["kv_content_replay"]["status"] == "pass"
    assert record["eager"]["relative_rms"] <= 0.002
    assert len(record["length_replays"]) == 2


@pytest.mark.parametrize("policy", ["stock-control", "k-cache", "v-cache", "kv-cache"])
@pytest.mark.parametrize("slots,live,capacity", [(168, 168, 32768), (48, 44, 131072)])
def test_bench_partial_audit_calls_public_wrapper(
    monkeypatch, policy, slots, live, capacity
):
    _partial_case(monkeypatch, policy, slots, live, capacity)


@pytest.mark.parametrize("fault", ["inactive", "nan", "rms", "shape"])
def test_bench_partial_faults_fail_closed(monkeypatch, fault):
    with pytest.raises(AssertionError):
        _partial_case(monkeypatch, "kv-cache", 168, 168, 32768, fault)


def _partial_case(monkeypatch, policy, slots, live, capacity, fault=None):
    from ow_bench import attention_stock_cache_policy as bench

    call = metadata_case(slots, live, capacity, torch.int64)
    fixture = dict(call=call, live=live, lengths=[capacity] * live)
    if fault == "inactive":
        fixture["lengths"][0] = 1
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua.arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(bench, "prelaunch_guard", lambda f: None)
    original_empty = torch.empty

    def empty(*args, **kwargs):
        if kwargs.get("dtype") == torch.float32:
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    class Kernel:
        def __getitem__(self, grid):
            def work(**kwargs):
                for name in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"):
                    target = kwargs[name]
                    target.fill_(1.0)
                    if ua._UA_DECODE_CACHE_POLICY == "kv-cache":
                        if fault == "nan":
                            target.flatten()[0] = float("nan")
                        if fault == "rms":
                            target.fill_(1.003)
                        if fault == "shape":
                            target.resize_((target.numel(),))

            return work

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", Kernel())
    record = bench.partial_parity(ua, fixture, policy)
    assert set(record["comparisons"]) == {"acc", "max", "sum"}
    assert all(g["exact_fraction"] == 1.0 for g in record["comparisons"].values())
    assert set(record["launch_audits"]) == {"stock", policy}
