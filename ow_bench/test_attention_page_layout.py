"""BRIEF.md v1 + Amendment1: bounds, mirror lifecycle and native replay gates."""

import ast
from contextlib import ExitStack
import gc
import importlib
from pathlib import Path
from unittest.mock import patch
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ow_bench import attention_page_layout as layout
from ow_bench import attention_page_layout_fixture as fm


def cpu_fixture():
    with ExitStack() as stack:
        for name in ("full", "randn", "tensor", "arange"):
            original = getattr(torch, name)

            def on_cpu(*args, _original=original, **kw):
                kw["device"] = "cpu"
                return _original(*args, **kw)

            stack.enter_context(patch.object(torch, name, on_cpu))
        return layout.make_fixture(fm.Spec("cpu-lifecycle", 48, 2, 65, 129, 16))


def launch_kwargs(fixture):
    call = fixture["call"]
    return dict(
        query_ptr=call["q"],
        key_cache_ptr=call["k"],
        value_cache_ptr=call["v"],
        block_tables_ptr=call["block_table"],
        seq_lens_ptr=call["seqused_k"],
        stride_k_cache_0=call["k"].stride(0),
        stride_k_cache_1=call["k"].stride(1),
        stride_v_cache_0=call["v"].stride(0),
        stride_v_cache_1=call["v"].stride(1),
    )


@pytest.mark.parametrize("selected", layout.VARIANTS)
def test_cpu_mirror_hook_and_replay_visibility(selected):
    fixture = cpu_fixture()
    kw = launch_kwargs(fixture)
    owned, rewritten = layout.rewrite_launch([fixture], selected, kw)
    assert owned is fixture and kw["key_cache_ptr"] is fixture["call"]["k"]
    flags = layout.LAYOUT_FLAGS.get(selected, (False, False))
    for field, flag in zip(("k", "v"), flags):
        actual = rewritten[{"k": "key_cache_ptr", "v": "value_cache_ptr"}[field]]
        expected = (
            fixture["mirrors"][field]["logical"] if flag else fixture["call"][field]
        )
        assert actual is expected
        assert rewritten[f"stride_{field}_cache_1"] == (64 if flag else 256)
    before = fixture["mirrors"]["k"]["logical"].view(torch.uint8).clone()
    fixture["call"]["k"].view(torch.uint8).bitwise_xor_(0x80)
    with pytest.raises(AssertionError):
        layout.mirror_guard(fixture, check_content=True)
    layout.sync_mirrors(fixture)
    assert not torch.equal(before, fixture["mirrors"]["k"]["logical"].view(torch.uint8))
    fixture["call"]["k"].view(torch.uint8).bitwise_xor_(0x80)
    layout.sync_mirrors(fixture)
    assert torch.equal(before, fixture["mirrors"]["k"]["logical"].view(torch.uint8))
    layout.prelaunch(fixture)


@pytest.mark.parametrize(
    "keyword",
    [
        "query_ptr",
        "key_cache_ptr",
        "value_cache_ptr",
        "block_tables_ptr",
        "seq_lens_ptr",
    ],
)
def test_cpu_hook_rejects_unowned_tensor_even_at_same_pointer(keyword):
    fixture = cpu_fixture()
    kw = launch_kwargs(fixture)
    kw[keyword] = kw[keyword].view_as(kw[keyword])
    assert kw[keyword].data_ptr() == launch_kwargs(fixture)[keyword].data_ptr()
    with pytest.raises(AssertionError):
        layout.rewrite_launch([fixture], "both-head-major", kw)


def test_cpu_fixture_lifetime_has_no_global_owner():
    fixture = cpu_fixture()
    refs = [weakref.ref(m["pool"]) for m in fixture["mirrors"].values()]
    kw = launch_kwargs(fixture)
    _, changed = layout.rewrite_launch([fixture], "both-head-major", kw)
    del fixture, kw, changed, _
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("field", ["k", "v"])
@pytest.mark.parametrize("side", [0, -1])
def test_cpu_mirror_guard_rejects_corruption(field, side):
    fixture = cpu_fixture()
    fixture["mirrors"][field]["pool"][side, 0, 0, 0] = 0
    with pytest.raises(AssertionError):
        layout.prelaunch(fixture)


@pytest.mark.parametrize("selected", layout.VARIANTS[1:])
@pytest.mark.parametrize("pair", [0, 1])
@pytest.mark.parametrize("page", [0, 1, 131071, 131072, 196607])
def test_cpu_actual_shader_addresses_and_byte_order(selected, pair, page):
    source = (
        Path(layout.__file__).with_name("attention_page_layout_kernel.py").read_text()
    )
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef)
        and n.name == "kernel_unified_attention_page_layout"
    )
    flags = layout.LAYOUT_FLAGS[selected]
    d = np.arange(128, dtype=np.int64)
    t = np.arange(64, dtype=np.int64)
    logical = np.arange(64 * 4 * 64, dtype=np.int64).reshape(64, 4, 64) % 256
    for field, flag in zip(("k", "v"), flags):
        branch = next(
            n
            for n in fn.body
            if isinstance(n, ast.If)
            and isinstance(n.test, ast.Name)
            and n.test.id == field.upper() + "_HEAD_MAJOR"
        )
        assignment = (branch.body if flag else branch.orelse)[0]
        assert isinstance(assignment, ast.Assign)
        env = dict(
            kv_head0=pair * 2,
            HD=64,
            TILE=64,
            offs_d2=d,
            offs_t=t,
            stride_k_cache_1=64 if flags[0] else 256,
            stride_v_cache_1=64 if flags[1] else 256,
        )
        offsets = eval(
            compile(ast.Expression(assignment.value), "actual shader", "eval"), {}, env
        )
        offsets = offsets if field == "v" else offsets.T
        physical = (
            logical.transpose(1, 0, 2).reshape(-1) if flag else logical.reshape(-1)
        )
        assert offsets.shape == (64, 128)
        assert 0 <= offsets.min() and offsets.max() < 16384
        assert len(np.unique(offsets)) == 8192
        np.testing.assert_array_equal(
            physical[offsets], logical[:, pair * 2 : pair * 2 + 2].reshape(64, 128)
        )
        byte_addresses = np.int64(page) * np.int64(16384) + offsets
        assert byte_addresses.min() >= page * 16384
        assert byte_addresses.max() < (page + 1) * 16384
        if page >= 131072:
            assert byte_addresses.min() >= 2**31


@pytest.mark.parametrize("spec", [fm.PRIMARY, fm.SECONDARY])
@pytest.mark.parametrize("selected", layout.VARIANTS)
@pytest.mark.parametrize("fp8out", [False, True])
def test_cpu_public_dispatch_retains_split_and_reduce(
    monkeypatch, spec, selected, fp8out
):
    from aiter.ops.triton.utils._triton import arch_info

    with patch.object(arch_info, "get_arch", return_value="gfx1250"):
        ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    launches = []

    class NativeLaunch:
        def __init__(self, identity):
            self.identity = identity

        def __getitem__(self, grid):
            def launch(**kw):
                launches.append(dict(identity=self.identity, grid=grid, kw=kw))
                return SimpleNamespace(
                    hash="synthetic",
                    asm={
                        "amdgcn": ".amdhsa_private_segment_fixed_size 0\n.vgpr_count: 1\n.sgpr_count: 1\n"
                    },
                    metadata=SimpleNamespace(name="synthetic", shared=0, num_warps=1),
                )

            return launch

    monkeypatch.setattr(ua, "kernel_unified_attention_decode_2h", NativeLaunch("stock"))
    monkeypatch.setattr(
        layout, "kernel_unified_attention_page_layout", NativeLaunch("experimental")
    )
    monkeypatch.setattr(ua, "_reduce_segments_kernel_gfx1250", NativeLaunch("reduce"))

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    q = tensor((spec.slots, 32, 64), fm.FP8)
    cache = tensor((spec.pool_pages, 64, 4, 64), fm.FP8)
    scale = tensor((1,), torch.float32)
    call = dict(
        q=q,
        k=cache,
        v=cache,
        out=tensor(q.shape, fm.FP8 if fp8out else fm.BF16),
        block_table=tensor((192, (spec.maximum + 63) // 64), torch.int32),
        seqused_k=tensor((spec.slots,), torch.int64),
        cu_seqlens_q=tensor((spec.slots + 1,), torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=spec.maximum,
        softmax_scale=0.125,
        softcap=0,
        causal=True,
        window_size=(-1, -1),
        equal_seqlen_q=True,
        backend="gluon",
        sinks=tensor((32,), fm.BF16),
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
        output_scale=scale if fp8out else None,
    )
    fixture = dict(
        spec=spec,
        bank=0,
        call=call,
        mirrors={field: layout.mirror_cache(cache) for field in ("k", "v")},
    )
    records = []
    with layout.steer(ua, selected, [fixture], records):
        assert ua.unified_attention(**call) is call["out"]
    assert [r["role"] for r in records] == [selected, "reduce"]
    assert launches[0]["grid"] == (2, spec.slots, spec.split)
    assert launches[0]["identity"] == (
        "stock" if selected == "stock" else "experimental"
    )
    assert launches[1]["identity"] == "reduce"
    assert launches[1]["kw"]["IS_FP8_OUT"] is fp8out
    assert launches[1]["kw"]["out_scale_ptr"] is call["output_scale"]


NUMERIC_ROWS = [
    (s.name, fmt)
    for s in (fm.PRIMARY, fm.SECONDARY, *fm.edge_specs())
    for fmt in (
        ("bf16", "fp8-shift2", "fp8-shift3", "fp8-shift4", "fp8-shift5")
        if s in (fm.PRIMARY, fm.SECONDARY)
        else ("bf16", "fp8-shift4")
    )
    if not (s.cancel and fmt != "bf16")
    if not (s == fm.SECONDARY and fmt == "fp8-shift2")
]


def test_cpu_secondary_shift2_rejects_existing_calibration_gate():
    # A toy attention-sized distribution identifies an unsuitable added output
    # scale before native scheduling. This is not a kernel or serving result.
    generator = torch.Generator().manual_seed(120523)
    values = (
        (torch.randn((168, 2048), generator=generator) / 131072**0.5)
        .to(fm.BF16)
        .float()
    )
    scale = values.abs().amax(1, keepdim=True) / 448
    dynamic = (values / scale).to(fm.FP8).float() * scale
    shifted = (values * 4).to(fm.FP8).float() / 4
    dynamic_rms = fm.relative(dynamic, values)["relative_rms"]
    shifted_rms = fm.relative(shifted, values)["relative_rms"]
    assert shifted_rms > 0.05 and shifted_rms > 1.25 * dynamic_rms
    assert (fm.SECONDARY.name, "fp8-shift2") not in NUMERIC_ROWS
    assert (fm.PRIMARY.name, "fp8-shift2") in NUMERIC_ROWS


def native_module():
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250" and ua._UA_DECODE_2H
    return ua


@pytest.mark.parametrize("selected", layout.VARIANTS[1:])
@pytest.mark.parametrize("name,fmt", NUMERIC_ROWS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="native gfx1250 required")
def test_gpu_served_and_content_replay(selected, name, fmt):
    specs = {s.name: s for s in (fm.PRIMARY, fm.SECONDARY, *fm.edge_specs())}
    with torch.no_grad():
        fixture = layout.make_fixture(specs[name], fmt=fmt)
        record = layout.validate_fixture(native_module(), fixture, selected)
    assert record["status"] == "pass" and record["selected"] == selected
    assert record["eager"]["relative_rms"] <= 0.002
    assert record["graphs_exact"] and record["guards_intact"]
    assert all(r["fresh_exact"] for r in record["replays"])


@pytest.mark.parametrize("selected", layout.VARIANTS[1:])
@pytest.mark.parametrize("field", ["k", "v"])
@pytest.mark.parametrize("length", [1, 65])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="native gfx1250 required")
def test_gpu_nan_tail_equivalence(selected, field, length):
    ua = native_module()
    spec = fm.Spec("nan-tail", 168, 1, length, 65, 2048)
    with torch.no_grad():
        fixture = layout.make_fixture(spec)
        call, active, records = fixture["call"], fm.active_mask(fixture), []
        clean = {}
        for variant in ("stock", selected):
            with layout.steer(ua, variant, [fixture], records):
                ua.unified_attention(**call)
            clean[variant] = call["out"].clone()
        fm.parity(clean[selected], clean["stock"], active)
        page = int(fixture["table_cpu"][0, length // 64])
        call[field][page, length % 64 :].fill_(float("nan"))
        layout.sync_mirrors(fixture)
        values = {}
        for variant in ("stock", selected):
            with layout.steer(ua, variant, [fixture], records):
                ua.unified_attention(**call)
            values[variant] = call["out"].clone()
        assert [r["role"] for r in records] == [
            "stock",
            "reduce",
            selected,
            "reduce",
        ] * 2
        assert torch.equal(
            torch.isnan(values[selected].float()), torch.isnan(values["stock"].float())
        )
        if field == "k":
            fm.exact(values["stock"], clean["stock"], active)
            fm.exact(values[selected], clean[selected], active)
        else:
            assert bool(torch.isnan(values["stock"].float()[active]).all())
        assert torch.equal(
            values[selected].view(torch.uint8)[~active],
            values["stock"].view(torch.uint8)[~active],
        )
        layout.prelaunch(fixture)
