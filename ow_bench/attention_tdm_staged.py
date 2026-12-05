"""BRIEF.md v1 + Amendment1: public TDM decode numerics, replay and gross energy."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from unittest.mock import patch

import numpy as np
import torch
import triton

from ow_bench import attention_decode_sweep as sweep
from ow_bench.power_sample import PowerSampler

BASELINE = "40c2bdd475e5b0b726394e65e3e1bc460606396e"
BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn
RMS_LIMIT = 0.002
CALLS, BANKS = 8, 4


@dataclass(frozen=True)
class Spec:
    name: str
    slots: int
    live: int
    context: int
    maximum: int
    pool_pages: int
    token_stride: int = 256
    strided_q: bool = False
    edges: bool = False
    sink: str = "bf16"
    length_type: str = "int64"
    qk_amplitude: float = 1.0
    cancel: bool = False
    nonunit: bool = False

    @property
    def split(self):
        return 2 if self.slots == 168 else 8


PRIMARY = Spec("tp2-32k", 168, 168, 32768, 131136, 196608)
SECONDARY = Spec("tp2-128k", 48, 44, 131072, 132160, 196608)


def edge_specs():
    return (
        Spec(
            "edge-strided",
            168,
            14,
            2049,
            2049,
            8192,
            512,
            True,
            True,
            "fp32",
            "int32",
            nonunit=True,
        ),
        Spec("edge-empty", 48, 14, 2049, 2049, 2048, edges=True, sink="none"),
        Spec(
            "edge-small-cancel",
            48,
            14,
            2049,
            2049,
            2048,
            edges=True,
            qk_amplitude=0.0625,
            cancel=True,
        ),
    )


def mapping(spec):
    assert spec.slots in (48, 168) and 0 < spec.live <= spec.slots
    assert 0 < spec.context <= spec.maximum <= 132160
    assert spec.pool_pages < 2**25 and spec.pool_pages > spec.live * (
        (spec.context + 63) // 64
    )
    assert spec.token_stride >= 256 and spec.token_stride % 16 == 0
    columns, pages = (spec.maximum + 63) // 64, (spec.context + 63) // 64
    count = spec.live * pages
    ids = np.arange(count, dtype=np.int64).reshape(spec.live, pages)
    middle = count // 2
    ids = np.where(ids >= middle, ids + spec.pool_pages - count, ids)
    table = np.zeros((192, columns), dtype=np.int32)
    table[: spec.live, :pages] = ids[:, ::-1]
    lengths = [spec.context] * spec.live + [0] * (spec.slots - spec.live)
    if spec.edges:
        pattern = (0, 1, 7, 63, 64, 65, 127, 128, 129, 257, 1023, 1024, 2048, 2049)
        lengths[: spec.live] = [pattern[i % len(pattern)] for i in range(spec.live)]
    assert 0 <= int(table.min()) <= int(table.max()) < spec.pool_pages
    assert len(np.unique(table[: spec.live, :pages])) == count
    return table, lengths


def validate_cpu():
    witnesses = 0
    for spec in (PRIMARY, SECONDARY, *edge_specs()):
        table, lengths = mapping(spec)
        for row in (0, spec.live - 1, spec.slots - 1, 191):
            for column in (0, (spec.context - 1) // 64, table.shape[1] - 1):
                for token, head, channel in ((0, 0, 0), (63, 3, 63)):
                    offset = (
                        (int(table[row, column]) * 64 + token) * spec.token_stride
                        + head * 64
                        + channel
                    )
                    assert 0 <= offset < spec.pool_pages * 64 * spec.token_stride
                    witnesses += 1
        assert len(lengths) == spec.slots and all(
            0 <= x <= spec.maximum for x in lengths
        )
        if spec.pool_pages == 196608:
            assert int(table.max()) * 64 * spec.token_stride > 2**31
    return dict(status="pass", specs=5, address_witnesses=witnesses, gpu_executed=False)


def guarded(shape, dtype, strided=False):
    factor = 2 if strided else 1
    size = math.prod(shape) * factor * {BF16: 2, FP8: 1}[dtype]
    pool = torch.full((size + 512,), 0xA5, dtype=torch.uint8, device="cuda")
    logical = pool[256:-256].view(dtype)
    if strided:
        logical = logical.reshape(shape[0], 2, *shape[1:])[:, 0]
    else:
        logical = logical.reshape(shape)
    return pool, logical


def make_fixture(spec, bank=0, fmt="bf16"):
    torch.manual_seed(120521 + bank)
    table_cpu, lengths = mapping(spec)
    table = torch.tensor(table_cpu, dtype=torch.int32, device="cuda")
    ids = torch.tensor(np.unique(table_cpu), dtype=torch.int64, device="cuda")
    pools, cache = {}, {}
    for field in ("k", "v"):
        pool = torch.full(
            (spec.pool_pages + 2, 64, spec.token_stride),
            0xA5,
            dtype=torch.uint8,
            device="cuda",
        )
        inner = pool[1:-1]
        values = inner[:, :, :256].view(FP8).reshape(spec.pool_pages, 64, 4, 64)
        # Finite poison is safe for masked PV: zero times NaN is still NaN.
        inner[:, :, :256].fill_(0)
        for begin in range(0, ids.numel(), 512):
            chosen = ids[begin : begin + 512]
            sample = torch.randn(
                (chosen.numel(), 64, 4, 64), dtype=torch.float32, device="cuda"
            )
            if field == "k":
                sample.mul_(spec.qk_amplitude)
            if field == "v" and spec.cancel:
                sample[:, 1::2] = -sample[:, ::2]
            values.view(torch.uint8)[chosen] = sample.to(FP8).view(torch.uint8)
        pools[field], cache[field] = pool, values
    q_pool, q = guarded((spec.slots, 32, 64), FP8, spec.strided_q)
    q.copy_(
        (
            torch.randn(q.shape, dtype=torch.float32, device="cuda") * spec.qk_amplitude
        ).to(FP8)
    )
    fp8out = fmt != "bf16"
    out_pool, out = guarded(q.shape, FP8 if fp8out else BF16, spec.strided_q)
    sink_dtype = dict(bf16=BF16, fp32=torch.float32).get(spec.sink)
    sinks = (
        None
        if sink_dtype is None
        else torch.randn((32,), dtype=sink_dtype, device="cuda")
    )
    descales = (0.5, 0.25, 2.0) if spec.nonunit else (1.0, 1.0, 1.0)
    call = dict(
        q=q,
        **cache,
        out=out,
        block_table=table,
        cu_seqlens_q=torch.arange(spec.slots + 1, dtype=torch.int32, device="cuda"),
        seqused_k=torch.tensor(
            lengths, dtype=getattr(torch, spec.length_type), device="cuda"
        ),
        max_seqlen_q=1,
        max_seqlen_k=spec.maximum,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        softcap=0,
        backend="gluon",
        equal_seqlen_q=True,
        sinks=sinks,
        **{
            f"{name}_descale": torch.full(
                (1,), scale, dtype=torch.float32, device="cuda"
            )
            for name, scale in zip(("q", "k", "v"), descales)
        },
    )
    if fp8out:
        shift = int(fmt.rsplit("shift", 1)[1])
        call["output_scale"] = torch.full(
            (1,), 2**-shift, dtype=torch.float32, device="cuda"
        )
    fixture = dict(
        spec=spec,
        bank=bank,
        format=fmt,
        call=call,
        lengths=lengths,
        table_cpu=table_cpu,
        ids=ids,
        pools=pools,
        q_pool=q_pool,
        out_pool=out_pool,
    )
    fixture["q_storage_before"] = q_pool.clone()
    poison_tail(fixture, lengths)
    prelaunch(fixture)
    return fixture


def poison_tail(fixture, lengths):
    table, call = fixture["table_cpu"], fixture["call"]
    for row, length in enumerate(lengths):
        if length and length % 64:
            page = int(table[row, length // 64])
            for field, value in (("k", 32.0), ("v", -64.0)):
                call[field][page, length % 64 :].fill_(value)


def guards(fixture, q_changed=False):
    for field in ("q_pool", "out_pool"):
        pool = fixture[field]
        assert bool((pool[:256] == 0xA5).all()) and bool((pool[-256:] == 0xA5).all())
    spec = fixture["spec"]
    if spec.strided_q:
        for field in ("q_pool", "out_pool"):
            inner = fixture[field][256:-256]
            assert bool((inner.reshape(spec.slots, 2, -1)[:, 1] == 0xA5).all())
    if not q_changed:
        assert torch.equal(fixture["q_pool"], fixture["q_storage_before"])
    for pool in fixture["pools"].values():
        assert bool((pool[[0, -1]] == 0xA5).all())
        if spec.token_stride > 256:
            assert bool((pool[:, :, 256:] == 0xA5).all())


def prelaunch(fixture, q_changed=False):
    spec, call = fixture["spec"], fixture["call"]
    assert call["q"].shape == call["out"].shape == (spec.slots, 32, 64)
    assert call["block_table"].shape == fixture["table_cpu"].shape
    assert (
        call["block_table"].dtype == torch.int32 and call["block_table"].stride(1) == 1
    )
    assert bool(
        ((call["block_table"] >= 0) & (call["block_table"] < spec.pool_pages)).all()
    )
    lengths = call["seqused_k"]
    assert bool(((lengths >= 0) & (lengths <= spec.maximum)).all())
    assert lengths.shape == (spec.slots,) and lengths.stride(0) == 1
    assert lengths.dtype == getattr(torch, spec.length_type)
    for field in ("k", "v"):
        assert call[field].shape == (spec.pool_pages, 64, 4, 64)
        assert call[field].stride() == (
            64 * spec.token_stride,
            spec.token_stride,
            64,
            1,
        )
        assert call[field].storage_offset() == 64 * spec.token_stride
    guards(fixture, q_changed)


def active_mask(fixture):
    return fixture["call"]["seqused_k"] > 0


def relative(actual, expected, active=None):
    a, b = actual.float(), expected.float()
    if active is not None:
        assert active.dtype == torch.bool and active.shape == (actual.shape[0],)
        a, b = a[active], b[active]
    assert a.shape == b.shape and a.numel() > 0
    assert bool(torch.isfinite(a).all() & torch.isfinite(b).all())
    difference = a - b
    rms = difference.square().mean().sqrt().item()
    denom = b.square().mean().sqrt().item()
    value = rms / max(denom, 1e-12)
    assert math.isfinite(value)
    return dict(
        rms=rms,
        denominator=denom,
        relative_rms=value,
        max_abs=difference.abs().max().item(),
    )


def parity(actual, stock, active):
    assert actual.shape == stock.shape
    assert active.dtype == torch.bool and active.shape == (actual.shape[0],)
    assert bool(active.any())
    # REQ18r1 established stock NaNs in zero-length rows. Their bytes must agree;
    # every positive-length row still passes the original finite numerical gates.
    assert torch.equal(
        actual.view(torch.uint8)[~active], stock.view(torch.uint8)[~active]
    )
    record = relative(actual, stock, active)
    assert record["relative_rms"] <= RMS_LIMIT, record
    torch.testing.assert_close(
        actual.float()[active], stock.float()[active], atol=0.015, rtol=0.01
    )
    return dict(
        status="pass",
        **record,
        fixed_rms_limit=RMS_LIMIT,
        element_atol=0.015,
        element_rtol=0.01,
        active_rows=int(active.sum().item()),
        empty_rows=int((~active).sum().item()),
        empty_bytes_exact=True,
    )


def exact(actual, expected, active=None):
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    values = actual.float() if active is None else actual.float()[active]
    assert values.numel() > 0 and bool(torch.isfinite(values).all())
    return dict(status="pass", exact=True, finite=True)


class KernelAudit:
    def __init__(self, kernel, role, spec, records):
        self.kernel, self.role, self.spec, self.records = kernel, role, spec, records

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kw):
            spec = self.spec
            if self.role in ("stock", "tdm"):
                assert tuple(grid) == (2, spec.slots, spec.split), (grid, spec)
                assert (
                    kw["NUM_SEGMENTS_PER_SEQ"] == spec.split and kw["IS_Q_FP8"] is True
                )
                assert kw["num_query_heads"] == 32
                assert kw["segm_output_ptr"].shape == (spec.slots, 32, spec.split, 64)
                assert (
                    kw["segm_max_ptr"].shape
                    == kw["segm_expsum_ptr"].shape
                    == (spec.slots, 32, spec.split)
                )
                assert all(
                    kw[n].dtype == torch.float32
                    for n in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr")
                )
                if self.role == "tdm":
                    assert (
                        kw["num_blocks"] == spec.pool_pages and kw["NUM_BUFFERS"] == 2
                    )
                    assert kw["num_stages"] == 1
                else:
                    assert kw["num_stages"] == 3
                assert kw["num_warps"] == 1 and kw["waves_per_eu"] == 2
            else:
                assert tuple(grid) == (spec.slots,)
                assert (kw["H"], kw["S"], kw["D"], kw["TILE_SIZE"]) == (
                    32,
                    spec.split,
                    64,
                    64,
                )
                assert kw["segm_output_ptr"].dtype == torch.float32
                assert kw["segm_tiles_ptr"] is None
                fp8out = kw["output_ptr"].dtype == FP8
                assert kw["IS_FP8_OUT"] is fp8out
                assert (kw["out_scale_ptr"] is not None) is fp8out
            binary = launch(**kw)
            asm = binary.asm["amdgcn"]

            def resource(field):
                found = re.findall(field + r"\s+(\d+)", asm)
                assert len(found) == 1
                return int(found[0])

            private = resource(r"\.amdhsa_private_segment_fixed_size")
            assert private == 0
            self.records.append(
                dict(
                    role=self.role,
                    grid=list(grid),
                    slots=spec.slots,
                    split=spec.split,
                    length_type=str(kw["seq_lens_ptr"].dtype),
                    sink_type=(
                        str(kw["sink_ptr"].dtype)
                        if self.role != "reduce" and kw["sink_ptr"] is not None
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
                        str(kw["output_ptr"].dtype)
                        if self.role == "reduce"
                        else "torch.float32"
                    ),
                    kv_strides=(
                        [
                            kw[n]
                            for n in (
                                "stride_k_cache_0",
                                "stride_k_cache_1",
                                "stride_v_cache_0",
                                "stride_v_cache_1",
                            )
                        ]
                        if self.role != "reduce"
                        else None
                    ),
                )
            )
            return binary

        return audited


@contextmanager
def steer(ua, enabled, spec, records):
    with patch.object(ua, "_UA_TDM_STAGED", enabled), patch.object(
        ua, "_UA_PRIMARY_DECODE_SPLIT", True
    ), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        KernelAudit(ua.kernel_unified_attention_decode_2h, "stock", spec, records),
    ), patch.object(
        ua,
        "kernel_unified_attention_decode_2h_tdm",
        KernelAudit(ua.kernel_unified_attention_decode_2h_tdm, "tdm", spec, records),
    ), patch.object(
        ua,
        "_reduce_segments_kernel_gfx1250",
        KernelAudit(ua._reduce_segments_kernel_gfx1250, "reduce", spec, records),
    ):
        yield


def repo_reference(fixture):
    call = fixture["call"]
    reference = sweep.load_attention_reference().ref_paged_attn
    rows = []
    for row, length in enumerate(fixture["lengths"]):
        if length:
            local = dict(
                call,
                q=call["q"][row : row + 1],
                block_table=call["block_table"][row : row + 1],
            )
            rows.append(sweep.reference(local, [length], reference))
    assert rows
    return torch.cat(rows)


def validate_fixture(ua, fixture):
    spec, call, records = fixture["spec"], fixture["call"], []
    active = active_mask(fixture)
    prelaunch(fixture)
    with steer(ua, False, spec, records):
        ua.unified_attention(**call)
    stock = call["out"].clone()
    with steer(ua, True, spec, records):
        ua.unified_attention(**call)
    candidate = call["out"].clone()
    print(
        json.dumps(
            dict(
                kind="eager_output_diagnostic",
                point=spec.name,
                format=fixture["format"],
                active_rows=int(active.sum().item()),
                empty_rows=int((~active).sum().item()),
                nonfinite_elements_by_row={
                    name: (~torch.isfinite(value.float())).flatten(1).sum(1).tolist()
                    for name, value in (("stock", stock), ("tdm", candidate))
                },
            )
        ),
        flush=True,
    )
    eager = parity(candidate, stock, active)
    assert [r["role"] for r in records] == ["stock", "reduce", "tdm", "reduce"]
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
        with steer(ua, False, spec, records):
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
        for name, value in (("stock", stock_dequant), ("tdm", candidate_dequant)):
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
    for name, enabled in (("stock", False), ("tdm", True)):
        with steer(ua, enabled, spec, records):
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
        changed = {}
        try:
            for name, enabled in (("stock", False), ("tdm", True)):
                graphs[name][0].replay()
                changed[name] = call["out"].clone()
                with steer(ua, enabled, spec, records):
                    ua.unified_attention(**call)
                exact(call["out"], changed[name], active)
            diff = parity(changed["tdm"], changed["stock"], active)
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
        for name in ("stock", "tdm"):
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
            for name, enabled in (("stock", False), ("tdm", True)):
                graphs[name][0].replay()
                values[name] = call["out"].clone()
                with steer(ua, enabled, spec, records):
                    ua.unified_attention(**call)
                exact(call["out"], values[name], active_now)
            diff = parity(values["tdm"], values["stock"], active_now)
            replay_rows.append(
                dict(field="length-" + label, stock_candidate=diff, fresh_exact=True)
            )
            if label == "restore":
                for name in ("stock", "tdm"):
                    exact(values[name], expected[name], active_now)
    prelaunch(fixture)
    assert sum(r["role"] == "stock" for r in records) == sum(
        r["role"] == "tdm" for r in records
    ) + int(calibration is not None)
    return dict(
        status="pass",
        spec=asdict(spec),
        bank=fixture["bank"],
        format=fixture["format"],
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


def group_graph(ua, fixtures, enabled):
    spec, records = fixtures[0]["spec"], []
    for fixture in fixtures:
        prelaunch(fixture)
    with steer(ua, enabled, spec, records):
        graph, retained = sweep.capture(
            lambda: [
                ua.unified_attention(**fixtures[i % BANKS]["call"])
                for i in range(CALLS)
            ],
            3,
        )
    graph.replay()
    expected = [f["call"]["out"].clone() for f in fixtures]
    role = "tdm" if enabled else "stock"
    assert [r["role"] for r in records] == [role, "reduce"] * (CALLS * 4)
    return dict(graph=graph, retained=retained, expected=expected, audits=records)


def event_samples(graph, repeats, inner):
    start = time.time()
    measured = sweep.time_graph(graph, repeats, inner)
    stop = time.time()
    assert all(math.isfinite(x) and x > 0 for x in measured["samples_us"])
    return dict(
        start_epoch_s=start,
        end_epoch_s=stop,
        samples_us=[x / CALLS for x in measured["samples_us"]],
        median_us=measured["median_us"] / CALLS,
        event_ms=sum(measured["samples_us"]) * inner / 1000,
        graph_calls=CALLS,
        repeats=repeats,
        inner=inner,
        total_calls=CALLS * repeats * inner,
    )


def measure(graph, seconds):
    probe = event_samples(graph, 3, 4)
    warm = max(1, math.ceil(1e6 / (probe["median_us"] * CALLS)))
    event_samples(graph, 1, warm)
    inner = max(1, math.ceil(seconds * 1e6 / (6 * probe["median_us"] * CALLS)))
    return event_samples(graph, 6, inner)


def phase_schedule():
    return [
        dict(
            point=point,
            format=fmt,
            round=round_id,
            name=name,
            phase=phase,
            selected="tdm" if name == "tdm" and phase == "candidate" else "stock",
        )
        for point in ("tp2-32k", "tp2-128k")
        for fmt in ("bf16", "fp8-shift4")
        for round_id in range(2)
        for name in (
            ("stock-control", "tdm") if round_id == 0 else ("tdm", "stock-control")
        )
        for phase in ("before", "candidate", "after")
    ]


def idle_window(seconds):
    torch.cuda.synchronize()
    start = time.time()
    time.sleep(seconds)
    return dict(start_epoch_s=start, end_epoch_s=time.time())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--power-jsonl", type=Path, required=True)
    parser.add_argument("--phase-seconds", type=float, default=10.0)
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()
    assert args.phase_seconds >= 10
    assert os.environ.get("TWIN_BUSY") == "0", "Requires an exclusive 1x lane"
    assert os.environ.get("HIP_VISIBLE_DEVICES", "").isdigit()
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert (
        ua.DEVICE_ARCH == "gfx1250" and ua._UA_DECODE_2H and ua._UA_PRIMARY_DECODE_SPLIT
    )
    root = Path(__file__).resolve().parents[1]
    result = dict(
        brief="v1",
        amendment=1,
        baseline=BASELINE,
        kind="attention_tdm_staged",
        triton=triton.__version__,
        numerical_bounds_changed=False,
        aiter_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        power_sampler_sha256=hashlib.sha256(
            (root / "ow_bench/power_sample.py").read_bytes()
        ).hexdigest(),
        time_graph_source_sha256=hashlib.sha256(
            (root / "ow_bench/attention_decode_sweep.py").read_bytes()
        ).hexdigest(),
        twin_busy=0,
        gpu_selector=os.environ["HIP_VISIBLE_DEVICES"],
        numerics=[],
        phases=[],
        idle=[],
        cpu=validate_cpu(),
        schedule=phase_schedule(),
        fixed_rms_limit=RMS_LIMIT,
        gross_saving_floor_pct=2.0,
        completed=False,
        correctness_passed=False,
        nomination_allowed=False,
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    with torch.no_grad(), (
        nullcontext() if args.correctness_only else PowerSampler(args.power_jsonl)
    ):
        for spec in edge_specs():
            for fmt in ("bf16",) if spec.cancel else ("bf16", "fp8-shift4"):
                fixture = make_fixture(spec, fmt=fmt)
                result["active_case"] = dict(name=spec.name, format=fmt, bank=0)
                save()
                result["numerics"].append(validate_fixture(ua, fixture))
                save()
                del fixture
        for spec in (PRIMARY, SECONDARY):
            for fmt in ("bf16", "fp8-shift4"):
                fixtures = [make_fixture(spec, bank=i, fmt=fmt) for i in range(BANKS)]
                for fixture in fixtures:
                    result["active_case"] = dict(
                        name=spec.name, format=fmt, bank=fixture["bank"]
                    )
                    save()
                    result["numerics"].append(validate_fixture(ua, fixture))
                    save()
                if args.correctness_only:
                    del fixtures
                    continue
                graphs = {
                    name: group_graph(ua, fixtures, name == "tdm")
                    for name in ("stock", "tdm")
                }
                for i in range(BANKS):
                    parity(
                        graphs["tdm"]["expected"][i],
                        graphs["stock"]["expected"][i],
                        active_mask(fixtures[i]),
                    )
                result["idle"].append(
                    dict(point=spec.name, format=fmt, phase="before", **idle_window(8))
                )
                save()
                for row in result["schedule"]:
                    if row["point"] != spec.name or row["format"] != fmt:
                        continue
                    selected = graphs[row["selected"]]
                    timing = measure(selected["graph"], args.phase_seconds)
                    for fixture, expected in zip(fixtures, selected["expected"]):
                        exact(fixture["call"]["out"], expected, active_mask(fixture))
                        prelaunch(fixture)
                    result["phases"].append(
                        dict(
                            **row,
                            **timing,
                            audits=selected["audits"],
                            requested_bytes_per_call=sum(fixtures[0]["lengths"])
                            * 4
                            * 64
                            * 2,
                            output_gate=dict(
                                status="pass",
                                exact=True,
                                finite=True,
                                guards_intact=True,
                                banks=BANKS,
                            ),
                        )
                    )
                    save()
                result["idle"].append(
                    dict(point=spec.name, format=fmt, phase="after", **idle_window(8))
                )
                save()
                del graphs, fixtures
    result["correctness_passed"] = True
    result["completed"] = True
    result["correctness_only"] = args.correctness_only
    result["active_case"] = None
    save()


if __name__ == "__main__":
    main()
