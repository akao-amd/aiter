"""BRIEF.md v1 + Amendment1: guarded mirrors and audited page-layout screen.

Only a bench-local selected JIT producer is replaced. Public NHD metadata,
stock producer selection, split choice, FP32 scratch and reduce stay B12.
This does not implement public PHTD dispatch or serving pool support.
"""

from contextlib import contextmanager
import hashlib
import re
from unittest.mock import patch

import torch

from ow_bench import attention_page_layout_fixture as fixture_math
from ow_bench.attention_page_layout_kernel import kernel_unified_attention_page_layout

from ow_bench.attention_page_layout_fixture import (
    active_mask,
    parity,
    relative,
    exact,
    repo_reference,
    guarded,
    BF16,
    FP8,
    sweep,
)
from dataclasses import asdict
import json


VARIANTS = ("stock", "static", "k-head-major", "v-head-major", "both-head-major")
LAYOUT_FLAGS = {
    "static": (False, False),
    "k-head-major": (True, False),
    "v-head-major": (False, True),
    "both-head-major": (True, True),
}


def mirror_cache(original):
    """Allocate physical PHTD with a logical PTHD view and two guard pages."""
    pages = original.shape[0]
    assert original.dtype == fixture_math.FP8
    assert tuple(original.shape[1:]) == (64, 4, 64)
    pool = torch.full(
        (pages + 2, 4, 64, 64), 0xA5, dtype=torch.uint8, device=original.device
    )
    logical = pool[1:-1].view(original.dtype).permute(0, 2, 1, 3)
    assert logical.stride() == (16384, 64, 4096, 1)
    assert logical.storage_offset() == 16384
    logical.view(torch.uint8).copy_(original.view(torch.uint8))
    return dict(pool=pool, logical=logical, original=original)


def make_fixture(spec, bank=0, fmt="bf16"):
    fixture = fixture_math.make_fixture(spec, bank, fmt)
    fixture["mirrors"] = {
        name: mirror_cache(fixture["call"][name]) for name in ("k", "v")
    }
    prelaunch(fixture)
    return fixture


def sync_mirrors(fixture):
    """Copies execute outside capture and measurement, before either replay."""
    if fixture["call"]["q"].is_cuda:
        assert not torch.cuda.is_current_stream_capturing()
    for name, mirror in fixture["mirrors"].items():
        assert mirror["original"] is fixture["call"][name]
        mirror["logical"].view(torch.uint8).copy_(
            fixture["call"][name].view(torch.uint8)
        )
    if fixture["call"]["q"].is_cuda:
        torch.cuda.synchronize()
    mirror_guard(fixture, check_content=True)


def mirror_guard(fixture, *, check_content=False):
    for name, mirror in fixture["mirrors"].items():
        pool, logical = mirror["pool"], mirror["logical"]
        assert mirror["original"] is fixture["call"][name]
        assert tuple(logical.shape) == tuple(fixture["call"][name].shape)
        assert logical.dtype == fixture_math.FP8
        assert logical.stride() == (16384, 64, 4096, 1)
        assert logical.storage_offset() == 16384
        assert bool((pool[[0, -1]] == 0xA5).all())
        if check_content:
            assert torch.equal(
                logical.view(torch.uint8), fixture["call"][name].view(torch.uint8)
            )


def prelaunch(fixture, q_changed=False):
    fixture_math.prelaunch(fixture, q_changed)
    mirror_guard(fixture, check_content=True)


def select_fixture(fixtures, kw):
    """Object identity prevents pointer-reuse aliases; no global registry."""
    matches = [f for f in fixtures if f["call"]["q"] is kw["query_ptr"]]
    assert len(matches) == 1, "Selected producer did not match an owned fixture"
    fixture = matches[0]
    for keyword, field in (
        ("key_cache_ptr", "k"),
        ("value_cache_ptr", "v"),
        ("block_tables_ptr", "block_table"),
        ("seq_lens_ptr", "seqused_k"),
    ):
        assert kw[keyword] is fixture["call"][field], (keyword, field)
    return fixture


def rewrite_launch(fixtures, selected, kw):
    assert selected in VARIANTS
    fixture = select_fixture(fixtures, kw)
    changed = dict(kw)
    if selected != "stock":
        flags = LAYOUT_FLAGS[selected]
        changed.update(K_HEAD_MAJOR=flags[0], V_HEAD_MAJOR=flags[1])
        for field, flag in zip(("k", "v"), flags):
            if flag:
                changed[{"k": "key_cache_ptr", "v": "value_cache_ptr"}[field]] = (
                    fixture["mirrors"][field]["logical"]
                )
            logical = changed[{"k": "key_cache_ptr", "v": "value_cache_ptr"}[field]]
            changed[f"stride_{field}_cache_0"] = logical.stride(0)
            changed[f"stride_{field}_cache_1"] = logical.stride(1)
    return fixture, changed


class KernelAudit:
    def __init__(self, kernel, selected, fixtures, records, *, reduce=False):
        self.kernel, self.selected = kernel, selected
        self.fixtures, self.records, self.reduce = fixtures, records, reduce

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kw):
            spec = self.fixtures[0]["spec"]
            if self.reduce:
                assert tuple(grid) == (spec.slots,)
                assert (kw["H"], kw["S"], kw["D"], kw["TILE_SIZE"]) == (
                    32,
                    spec.split,
                    64,
                    64,
                )
                assert kw["segm_tiles_ptr"] is None
                assert kw["segm_output_ptr"].dtype == torch.float32
                fp8out = kw["output_ptr"].dtype == fixture_math.FP8
                assert kw["IS_FP8_OUT"] is fp8out
                assert (kw["out_scale_ptr"] is not None) is fp8out
                changed = kw
                fixture_bank = None
            else:
                assert tuple(grid) == (2, spec.slots, spec.split), (grid, spec)
                assert kw["NUM_SEGMENTS_PER_SEQ"] == spec.split
                assert kw["num_query_heads"] == 32 and kw["IS_Q_FP8"] is True
                assert kw["segm_output_ptr"].shape == (
                    spec.slots,
                    32,
                    spec.split,
                    64,
                )
                assert (
                    kw["segm_max_ptr"].shape
                    == kw["segm_expsum_ptr"].shape
                    == (spec.slots, 32, spec.split)
                )
                assert all(
                    kw[n].dtype == torch.float32
                    for n in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr")
                )
                assert kw["num_stages"] == 3
                assert kw["num_warps"] == 1 and kw["waves_per_eu"] == 2
                fixture, changed = rewrite_launch(self.fixtures, self.selected, kw)
                fixture_bank = fixture["bank"]
            binary = launch(**changed)
            asm = binary.asm["amdgcn"]

            def resource(field):
                matches = re.findall(field + r"\s+(\d+)", asm)
                assert len(matches) == 1
                return int(matches[0])

            private = resource(r"\.amdhsa_private_segment_fixed_size")
            assert private == 0
            role = "reduce" if self.reduce else self.selected
            self.records.append(
                dict(
                    role=role,
                    selected=self.selected,
                    grid=list(grid),
                    bank=fixture_bank,
                    slots=spec.slots,
                    split=spec.split,
                    length_type=str(kw["seq_lens_ptr"].dtype),
                    sink_type=(
                        str(kw["sink_ptr"].dtype)
                        if not self.reduce and kw["sink_ptr"] is not None
                        else None
                    ),
                    cache_hash=binary.hash,
                    name=binary.metadata.name,
                    private_bytes=private,
                    shared_bytes=binary.metadata.shared,
                    vgpr=resource(r"\.vgpr_count:"),
                    sgpr=resource(r"\.sgpr_count:"),
                    assembly_sha256=hashlib.sha256(asm.encode()).hexdigest(),
                    tensor_load_sites=asm.count("tensor_load_to_lds"),
                    num_warps=binary.metadata.num_warps,
                    output_dtype=(
                        str(kw["output_ptr"].dtype) if self.reduce else "torch.float32"
                    ),
                    kv_strides=(
                        [
                            changed[n]
                            for n in (
                                "stride_k_cache_0",
                                "stride_k_cache_1",
                                "stride_v_cache_0",
                                "stride_v_cache_1",
                            )
                        ]
                        if not self.reduce
                        else None
                    ),
                    head_major_flags=(
                        list(LAYOUT_FLAGS.get(self.selected, (False, False)))
                        if not self.reduce
                        else None
                    ),
                )
            )
            return binary

        return audited


@contextmanager
def steer(ua, selected, fixtures, records):
    assert selected in VARIANTS and fixtures
    assert all(f["spec"] == fixtures[0]["spec"] for f in fixtures)
    kernel = (
        ua.kernel_unified_attention_decode_2h
        if selected == "stock"
        else kernel_unified_attention_page_layout
    )
    with patch.object(ua, "_UA_PRIMARY_DECODE_SPLIT", True), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        KernelAudit(kernel, selected, fixtures, records),
    ), patch.object(
        ua,
        "_reduce_segments_kernel_gfx1250",
        KernelAudit(
            ua._reduce_segments_kernel_gfx1250, selected, fixtures, records, reduce=True
        ),
    ):
        yield


def group_graph(ua, fixtures, selected):
    records = []
    for fixture in fixtures:
        prelaunch(fixture)
    with steer(ua, selected, fixtures, records):
        graph, retained = fixture_math.sweep.capture(
            lambda: [
                ua.unified_attention(**fixtures[i % fixture_math.BANKS]["call"])
                for i in range(fixture_math.CALLS)
            ],
            3,
        )
    graph.replay()
    expected = [f["call"]["out"].clone() for f in fixtures]
    assert [r["role"] for r in records] == [selected, "reduce"] * (
        fixture_math.CALLS * 4
    )
    return dict(
        graph=graph,
        retained=retained,
        expected=expected,
        audits=records,
        fixtures=fixtures,
    )


def validate_fixture(ua, fixture, selected):
    assert selected in VARIANTS and selected != "stock"
    spec, call, records = fixture["spec"], fixture["call"], []
    active = active_mask(fixture)
    prelaunch(fixture)
    with steer(ua, "stock", [fixture], records):
        ua.unified_attention(**call)
    stock = call["out"].clone()
    with steer(ua, selected, [fixture], records):
        ua.unified_attention(**call)
    candidate = call["out"].clone()
    print(
        json.dumps(
            dict(
                kind="eager_output_diagnostic",
                point=spec.name,
                format=fixture["format"],
                selected=selected,
                active_rows=int(active.sum().item()),
                empty_rows=int((~active).sum().item()),
                nonfinite_elements_by_row={
                    name: (~torch.isfinite(value.float())).flatten(1).sum(1).tolist()
                    for name, value in (("stock", stock), (selected, candidate))
                },
            )
        ),
        flush=True,
    )
    eager = parity(candidate, stock, active)
    assert [r["role"] for r in records] == ["stock", "reduce", selected, "reduce"]
    oracle = repo_reference(fixture)
    scale = call.get("output_scale", 1.0)
    stock_dequant, candidate_dequant = (
        stock.float()[active] * scale,
        candidate.float()[active] * scale,
    )
    torch.testing.assert_close(stock_dequant, oracle.float(), atol=0.15, rtol=0.15)
    torch.testing.assert_close(candidate_dequant, oracle.float(), atol=0.15, rtol=0.15)
    stock_reference = sweep.comparison(stock_dequant, oracle, atol=0.15, rtol=0.15)
    candidate_reference = sweep.comparison(
        candidate_dequant, oracle, atol=0.15, rtol=0.15
    )
    calibration = None
    if fixture["format"] != "bf16" and not spec.edges:
        from aiter.ops.quant import per_token_quant_hip

        _, bf16 = guarded(call["out"].shape, BF16)
        with steer(ua, "stock", [fixture], records):
            ua.unified_attention(**dict(call, out=bf16, output_scale=None))
        bf16_active = bf16.float()[active].to(BF16)
        active_rows = int(active.sum().item())
        quant, qscale = per_token_quant_hip(
            bf16_active.reshape(active_rows, -1), quant_dtype=FP8
        )
        dynamic = (quant.float() * qscale.reshape(active_rows, -1)).reshape(
            bf16_active.shape
        )
        baseline_quant_rms = relative(dynamic, bf16_active)["relative_rms"]
        calibration = {}
        for name, value in (("stock", stock_dequant), (selected, candidate_dequant)):
            err = relative(value, bf16_active)
            assert (
                err["relative_rms"] <= 0.05
                and err["relative_rms"] <= 1.25 * baseline_quant_rms
            ), err
            calibration[name] = dict(
                **err,
                dynamic_quant_rms=baseline_quant_rms,
                rms_limit=0.05,
                quant_ratio_limit=1.25,
            )
    graphs, expected = {}, {}
    for name, enabled in (("stock", "stock"), (selected, selected)):
        with steer(ua, enabled, [fixture], records):
            graph, retained = sweep.capture(lambda: ua.unified_attention(**call), 3)
        graph.replay()
        expected[name] = call["out"].clone()
        exact(call["out"], stock if name == "stock" else candidate, active)
        graphs[name] = (graph, retained)
    replay_rows = []
    for field in ("q", "k", "v"):
        target = call[field].view(torch.uint8)
        saved = (
            target.clone() if spec.qk_amplitude < 1 and field in ("q", "k") else None
        )
        target.bitwise_xor_(0x80)
        if saved is not None:
            # Give the small-QK fixture a visible perturbation, then restore exact bytes.
            target.copy_(
                (call[field].float() * 64).clamp(-448, 448).to(FP8).view(torch.uint8)
            )
        sync_mirrors(fixture)
        changed = {}
        try:
            for name, enabled in (("stock", "stock"), (selected, selected)):
                graphs[name][0].replay()
                changed[name] = call["out"].clone()
                with steer(ua, enabled, [fixture], records):
                    ua.unified_attention(**call)
                exact(call["out"], changed[name], active)
            diff = parity(changed[selected], changed["stock"], active)
            visible = relative(changed["stock"], stock, active)["relative_rms"]
            assert visible >= 0.02, (spec.name, field, visible)
            replay_rows.append(
                dict(
                    field=field,
                    visibility=visible,
                    stock_candidate=diff,
                    fresh_exact=True,
                    restored_exact=True,
                )
            )
        finally:
            if saved is None:
                target.bitwise_xor_(0x80)
            else:
                target.copy_(saved)
        sync_mirrors(fixture)
        for name in ("stock", selected):
            graphs[name][0].replay()
            exact(call["out"], expected[name], active)
        prelaunch(fixture)
    if spec.edges:
        original_lengths = list(fixture["lengths"])
        grown = [min(spec.maximum, max(1, x + 65)) for x in original_lengths]
        # All table IDs were initialized in make_fixture before lengths change.
        for label, lengths in (
            ("grow", grown),
            ("shrink", [1] * spec.slots),
            ("restore", original_lengths),
        ):
            call["seqused_k"].copy_(
                torch.tensor(lengths, dtype=call["seqused_k"].dtype, device="cuda")
            )
            fixture["lengths"] = lengths
            active_now = active_mask(fixture)
            prelaunch(fixture)
            values = {}
            for name, enabled in (("stock", "stock"), (selected, selected)):
                graphs[name][0].replay()
                values[name] = call["out"].clone()
                with steer(ua, enabled, [fixture], records):
                    ua.unified_attention(**call)
                exact(call["out"], values[name], active_now)
            diff = parity(values[selected], values["stock"], active_now)
            replay_rows.append(
                dict(field="length-" + label, stock_candidate=diff, fresh_exact=True)
            )
            if label == "restore":
                for name in ("stock", selected):
                    exact(values[name], expected[name], active_now)
    prelaunch(fixture)
    assert sum(r["role"] == "stock" for r in records) == sum(
        r["role"] == selected for r in records
    ) + int(calibration is not None)
    return dict(
        status="pass",
        spec=asdict(spec),
        bank=fixture["bank"],
        format=fixture["format"],
        selected=selected,
        eager=eager,
        reference_atol=0.15,
        reference_rtol=0.15,
        stock_reference=stock_reference,
        candidate_reference=candidate_reference,
        calibration=calibration,
        replays=replay_rows,
        graphs_exact=True,
        guards_intact=True,
        audits=records,
    )
