"""BRIEF.md v1 + Amendment1: served SWA length gates and exclusive gross J."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch
import triton

from ow_bench import attention_decode_sweep as sweep
from ow_bench.attention_bench_utils import measure, schedule, storage_record
from ow_bench.power_sample import PowerSampler

FORMATS = ((False, 4), (True, 2), (True, 3), (True, 4), (True, 5))
INPUT_STDS = (1.0, 0.0625)
EDGE_LENGTHS = [0, 1, 7, 63, 64, 65, 126, 127, 128, 129, 255, 257, 2048, 2049]
TIMING_NAMES = ("stock-control", "narrow")


def ring_bases(slots, pool_pages):
    """Back four distinct tail pages per row, with half above the 2 GiB offset."""
    assert slots in (48, 168) and pool_pages > 2**31 // 16384 + slots * 4
    half = slots // 2
    bases = [
        row * 4 if row < half else pool_pages - (slots - row) * 4
        for row in range(slots)
    ]
    assert min(bases) >= 0 and max(bases) + 4 <= pool_pages
    assert len({page for base in bases for page in range(base, base + 4)}) == slots * 4
    assert bases[half] * 16384 > 2**31
    return bases


def make_fixture(
    slots,
    live,
    maximum,
    *,
    edges=False,
    fp8out=False,
    shift=4,
    length_dtype=torch.int64,
    sinks=True,
    strided=False,
    input_std=1.0,
    table_rows=None,
):
    """Keep all graph rows and every clamped prefetch mapping physically backed."""
    device = torch.device("cuda", 0)
    assert input_std in INPUT_STDS
    torch.manual_seed(120518)
    pool_pages = 196608
    bases = torch.tensor(
        ring_bases(slots, pool_pages), device=device, dtype=torch.int32
    )
    owned = (
        (bases[:, None] + torch.arange(4, device=device, dtype=torch.int32))
        .flatten()
        .long()
    )
    caches = {}
    for name in ("k", "v"):
        pool = torch.empty(
            (pool_pages, 64, 4, 64), device=device, dtype=torch.float8_e4m3fn
        )
        values = (
            torch.randn((slots * 4, 64, 4, 64), device=device, dtype=torch.float32)
            * input_std
        ).to(pool.dtype)
        pool.view(torch.uint8)[owned] = values.view(torch.uint8)
        caches[name] = pool
    q_backing = torch.empty(
        (slots, 2 if strided else 1, 32, 64), device=device, dtype=torch.float8_e4m3fn
    )
    q = q_backing[:, 0]
    q.copy_(
        (torch.randn(q.shape, device=device, dtype=torch.float32) * input_std).to(
            q.dtype
        )
    )
    out_backing = torch.empty(
        q_backing.shape, device=device, dtype=q.dtype if fp8out else torch.bfloat16
    )
    out = out_backing[:, 0]
    pages = triton.cdiv(maximum, 64)
    table = (
        bases[:, None]
        + torch.arange(pages, device=device, dtype=torch.int32)[None, :] % 4
    )
    table_rows = slots if table_rows is None else table_rows
    assert table_rows >= slots
    if table_rows > slots:
        table = torch.cat((table, table[:1].expand(table_rows - slots, -1)), dim=0)
    scale = torch.tensor([1.0], device=device, dtype=torch.float32)
    lengths = EDGE_LENGTHS[:] if edges else [maximum] * live
    assert len(lengths) == live
    call = dict(
        q=q,
        out=out,
        **caches,
        seqused_k=torch.zeros((slots,), device=device, dtype=length_dtype),
        cu_seqlens_q=torch.arange(slots + 1, device=device, dtype=torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=maximum,
        softmax_scale=0.125,
        causal=True,
        window_size=(126, 0),
        block_table=table,
        softcap=0,
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
        output_scale=scale * (2.0**-shift) if fp8out else None,
        sinks=(
            torch.randn((32,), device=device, dtype=torch.bfloat16) if sinks else None
        ),
        backend="gluon",
    )
    fixture = dict(
        call=call,
        owned=owned,
        bases=bases,
        live=live,
        input_std=input_std,
        table_rows=table_rows,
        q_backing=q_backing,
        out_backing=out_backing,
    )
    publish_lengths(fixture, lengths)
    return fixture


def publish_lengths(fixture, lengths):
    call = fixture["call"]
    assert len(lengths) == fixture["live"]
    assert all(0 <= length <= call["max_seqlen_k"] for length in lengths)
    # Every table entry already maps to an allocated page, including future tails.
    call["seqused_k"].zero_()
    call["seqused_k"][: len(lengths)].copy_(
        torch.tensor(lengths, device=call["q"].device, dtype=call["seqused_k"].dtype)
    )
    fixture["lengths"] = list(lengths)
    prelaunch_guard(fixture)


def prelaunch_guard(fixture):
    call, live = fixture["call"], fixture["live"]
    slots = call["seqused_k"].numel()
    assert slots in (48, 168) and call["q"].shape == call["out"].shape == (
        slots,
        32,
        64,
    )
    assert 0 < call["max_seqlen_k"] <= 1048576
    assert fixture["table_rows"] >= slots
    assert call["block_table"].shape == (
        fixture["table_rows"],
        triton.cdiv(call["max_seqlen_k"], 64),
    )
    lengths, table = call["seqused_k"], call["block_table"]
    assert bool(((lengths >= 0) & (lengths <= call["max_seqlen_k"])).all())
    assert bool((lengths[live:] == 0).all())
    for name in ("k", "v"):
        pool = call[name]
        assert pool.shape[1:] == (64, 4, 64) and pool.is_contiguous()
        assert pool.untyped_storage().nbytes() > 2**31
        assert bool(((table >= 0) & (table < pool.shape[0])).all())
    assert int(table.max()) * 16384 > 2**31
    expected = (
        fixture["bases"][:, None]
        + torch.arange(table.shape[1], device=table.device, dtype=torch.int32)[None, :]
        % 4
    )
    if fixture["table_rows"] > slots:
        expected = torch.cat(
            (expected, expected[:1].expand(fixture["table_rows"] - slots, -1)), dim=0
        )
    torch.testing.assert_close(table, expected, atol=0, rtol=0)


@contextmanager
def steer(ua, selected, observed):
    assert selected in ("stock", *TIMING_NAMES)
    kernel = ua._unified_attention_kernel_2d_gfx1250

    class Audit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(**kwargs):
                slots = kwargs["seq_lens_ptr"].numel()
                narrow = (
                    selected == "narrow" and kwargs["seq_lens_ptr"].dtype == torch.int64
                )
                assert tuple(grid) == (4, slots)
                assert kwargs["NARROW_SEQ_LEN"] is narrow
                assert (
                    kwargs["TILE_SIZE"],
                    kwargs["BLOCK_M"],
                    kwargs["LOOP_VARIANT"],
                    kwargs["NUM_BUFFERS"],
                    kwargs["SLIDING_WINDOW"],
                ) == (64, 16, 0, 2, 127)
                assert kwargs["ALL_DECODE"] and not kwargs["SPEC_DECODE"]
                assert not kwargs["SHUFFLED_KV_CACHE"] and not kwargs["USE_TDM_STORE"]
                assert (kwargs["num_warps"], kwargs["waves_per_eu"]) == (1, 2)
                observed.append(
                    dict(
                        selected=selected,
                        narrow=narrow,
                        grid=list(grid),
                        slots=slots,
                        length_dtype=str(kwargs["seq_lens_ptr"].dtype),
                        output_dtype=str(kwargs["output_ptr"].dtype),
                        scaled=kwargs["out_scale_ptr"] is not None,
                        query_stride=kwargs["query_stride_0"],
                        output_stride=kwargs["output_stride_0"],
                        window=127,
                        tile=64,
                        block_m=16,
                        variant=0,
                        buffers=2,
                        num_warps=1,
                        waves_per_eu=2,
                        tdm_store=False,
                    )
                )
                return launch(**kwargs)

            return checked

    with patch.object(ua, "_UA_SWA_LENGTH_NARROW", selected == "narrow"), patch.object(
        ua, "_unified_attention_kernel_2d_gfx1250", Audit()
    ):
        yield


def active_mask(fixture):
    return fixture["call"]["seqused_k"] > 0


def parity(actual, expected, active):
    # Empty rows can contain stock NaNs; compare their bytes without an RMS claim.
    torch.testing.assert_close(
        actual.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
    )
    a, b = actual.float()[active], expected.float()[active]
    assert a.numel() > 0 and bool(torch.isfinite(a).all() & torch.isfinite(b).all())
    rms, denom = (a - b).square().mean().sqrt().item(), b.square().mean().sqrt().item()
    relative = rms / max(denom, 1e-30)
    assert math.isfinite(relative) and relative <= 0.002
    return dict(
        exact=True,
        active_rows=int(active.sum()),
        empty_rows=int((~active).sum()),
        elements=a.numel(),
        relative_rms=relative,
        max_abs=(a - b).abs().max().item(),
        empty_bytes_exact=True,
    )


def reference(fixture):
    call, rows = fixture["call"], []
    ref = sweep.load_attention_reference().ref_paged_attn
    for seq, length in enumerate(fixture["lengths"]):
        if length == 0:
            continue
        first = max(0, length - 127) // 64
        last = triton.cdiv(length, 64)
        ids = call["block_table"][seq, first:last].long()
        k = call["k"].view(torch.uint8)[ids].view(call["k"].dtype)
        v = call["v"].view(torch.uint8)[ids].view(call["v"].dtype)
        local = torch.arange(last - first, device=k.device, dtype=torch.int32)[None, :]
        rows.append(
            ref(
                query=call["q"][seq : seq + 1],
                key_cache=k,
                value_cache=v,
                query_lens=[1],
                kv_lens=[length - first * 64],
                block_tables=local,
                scale=call["softmax_scale"],
                out_dtype=torch.float32,
                sliding_window=127,
                sinks=call["sinks"],
                q_descale=call["q_descale"],
                k_descale=call["k_descale"],
                v_descale=call["v_descale"],
            )
        )
    return torch.cat(rows)


def output_reference(fixture, expected):
    """Apply output saturation to the mathematical FP32 attention reference."""
    call = fixture["call"]
    scale = call["output_scale"]
    if scale is None:
        assert call["out"].dtype == torch.bfloat16
        return expected, dict(output_saturation=False, clipped_elements=0, scale=None)
    assert call["out"].dtype == torch.float8_e4m3fn
    assert scale.numel() == 1 and bool(torch.isfinite(scale).all() & (scale > 0).all())
    bound = torch.finfo(call["out"].dtype).max * scale
    clipped = (expected.abs() > bound).sum().item()
    return expected.clamp(-bound, bound), dict(
        output_saturation=True,
        clipped_elements=int(clipped),
        scale=scale.item(),
    )


def stock_sink_diagnostic(ua, *, nonunit):
    """Record the existing nonunit-sink deviation separately from served gates."""
    fixture = make_fixture(48, 1, 1)
    call, device = fixture["call"], fixture["call"]["q"].device
    call["q"].zero_()
    payload_shape = (48 * 4, 64, 4, 64)
    for name, value in (("k", 0.0), ("v", 1.0)):
        payload = torch.full(
            payload_shape, value, device=device, dtype=call[name].dtype
        )
        call[name].view(torch.uint8)[fixture["owned"]] = payload.view(torch.uint8)
    call["sinks"] = torch.ones((32,), device=device, dtype=torch.bfloat16)
    if nonunit:
        call["q_descale"] = call["k_descale"] = torch.tensor(
            [1 / 16], device=device, dtype=torch.float32
        )
    prelaunch_guard(fixture)
    stock, stock_audit = fresh(ua, fixture, "stock")
    candidate, candidate_audit = fresh(ua, fixture, "narrow")
    gate = parity(candidate, stock, active_mask(fixture))
    expected = reference(fixture)
    actual = stock.float()[active_mask(fixture)]
    assert expected.shape == actual.shape == (1, 32, 64)
    mathematical = 1 / (1 + math.exp(1))
    torch.testing.assert_close(
        expected, torch.full_like(expected, mathematical), atol=1e-6, rtol=1e-6
    )
    repo_close = bool(((actual - expected).abs() <= 0.15 + 0.15 * expected.abs()).all())
    assert repo_close is (not nonunit), (
        nonunit,
        actual.min().item(),
        actual.max().item(),
    )
    if nonunit:
        assert actual.min().item() >= 0.499 and actual.max().item() <= 0.501
    relative = (
        actual - expected
    ).square().mean().sqrt().item() / expected.square().mean().sqrt().item()
    return dict(
        diagnostic_only=True,
        nomination_allowed=False,
        nonunit=nonunit,
        q_k_descale_product=1 / 256 if nonunit else 1.0,
        mathematical_reference=mathematical,
        stock_min=actual.min().item(),
        stock_max=actual.max().item(),
        relative_rms_vs_mathematical=relative,
        mathematical_reference_repo_tolerance=repo_close,
        known_stock_deviation=nonunit,
        sinks_dtype=str(call["sinks"].dtype),
        candidate_stock=gate,
        stock_audit=stock_audit,
        candidate_audit=candidate_audit,
        status="pass",
    )


def fresh(ua, fixture, selected):
    out = torch.empty_strided(
        fixture["call"]["out"].shape,
        fixture["call"]["out"].stride(),
        device=fixture["call"]["q"].device,
        dtype=fixture["call"]["out"].dtype,
    )
    audit = []
    with steer(ua, selected, audit):
        ua.unified_attention(**{**fixture["call"], "out": out})
    assert audit
    return out, audit


def flip(fixture, name):
    call = fixture["call"]
    if fixture["input_std"] == 0.0625 and name in ("q", "k"):
        # Tiny QK logits need a larger poison to make stale content visible.
        saved = fixture.setdefault("content_saved", {})
        raw = call[name].view(torch.uint8)
        target = raw if name == "q" else raw[fixture["owned"]]
        if name in saved:
            replacement = saved.pop(name)
        else:
            saved[name] = target.clone()
            value = target.view(call[name].dtype).float() * -256
            assert bool(torch.isfinite(value).all() & (value.abs() <= 448).all())
            replacement = value.to(call[name].dtype).view(torch.uint8)
        if name == "q":
            raw.copy_(replacement)
        else:
            raw[fixture["owned"]] = replacement
        return
    if name == "q":
        call["q"].view(torch.uint8).bitwise_xor_(0x80)
    else:
        raw, ids = call[name].view(torch.uint8), fixture["owned"]
        raw[ids] = raw[ids].bitwise_xor(0x80)


def validate(ua, fixture, selected):
    prelaunch_guard(fixture)
    call, audits, outputs, graphs, buffers = fixture["call"], {}, {}, {}, {}
    active = active_mask(fixture)
    unit_descales = {name: call[name + "_descale"].item() for name in ("q", "k", "v")}
    assert unit_descales == dict(q=1.0, k=1.0, v=1.0)
    for arm in ("stock", selected):
        outputs[arm], audits[arm] = fresh(ua, fixture, arm)
    result = dict(
        eager=parity(outputs[selected], outputs["stock"], active), audits=audits
    )
    expected, reference_contract = output_reference(fixture, reference(fixture))
    for out in outputs.values():
        dequant = out.float()[active]
        if call["output_scale"] is not None:
            dequant = dequant * call["output_scale"]
        torch.testing.assert_close(dequant, expected, atol=0.15, rtol=0.15)
    result["fp32_reference_repo_tolerance"] = True
    result["unit_descales"] = unit_descales
    result["sinks_dtype"] = (
        str(call["sinks"].dtype) if call["sinks"] is not None else None
    )
    result["reference_contract"] = reference_contract
    initial = {arm: out.clone() for arm, out in outputs.items()}
    result["capture_audits"] = {}
    for arm in ("stock", selected):
        capture_audit = []
        with steer(ua, arm, capture_audit):
            graphs[arm], buffers[arm] = sweep.capture(
                lambda a=arm: ua.unified_attention(**{**call, "out": outputs[a]}), 3
            )
        graphs[arm].replay()
        torch.cuda.synchronize()
        parity(outputs[arm], initial[arm], active)
        result["capture_audits"][arm] = capture_audit
    snapshot = dict(
        q=call["q"].view(torch.uint8).clone(),
        k=call["k"].view(torch.uint8)[fixture["owned"]].clone(),
        v=call["v"].view(torch.uint8)[fixture["owned"]].clone(),
        table=call["block_table"].clone(),
        lengths=call["seqused_k"].clone(),
    )
    result["content_replays"] = []
    for name in ("q", "k", "v"):
        flip(fixture, name)
        try:
            for out in outputs.values():
                out.view(torch.uint8).fill_(0x7F)
            for graph in graphs.values():
                graph.replay()
            torch.cuda.synchronize()
            record = dict(
                name=name,
                mutation_kind=(
                    "sign-and-amplify-256"
                    if fixture["input_std"] == 0.0625 and name in ("q", "k")
                    else "sign-bit"
                ),
                parity=parity(outputs[selected], outputs["stock"], active),
                fresh={},
            )
            for arm in ("stock", selected):
                out, audit = fresh(ua, fixture, arm)
                record["fresh"][arm] = dict(
                    parity=parity(outputs[arm], out, active), audit=audit
                )
            before, after = (
                initial["stock"].float()[active],
                outputs["stock"].float()[active],
            )
            change = (after - before).square().mean().sqrt().item() / max(
                before.square().mean().sqrt().item(), 1e-30
            )
            assert math.isfinite(change) and change >= 0.02
            record["observable_relative_rms"] = change
            result["content_replays"].append(record)
        finally:
            flip(fixture, name)
        for graph in graphs.values():
            graph.replay()
        torch.cuda.synchronize()
        for arm in ("stock", selected):
            parity(outputs[arm], initial[arm], active)
    result["length_replays"] = []
    original = list(fixture["lengths"])
    try:
        for delta in (-1, 0):
            lengths = [max(0, value + delta) for value in original]
            publish_lengths(fixture, lengths)
            active_now = active_mask(fixture)
            for graph in graphs.values():
                graph.replay()
            torch.cuda.synchronize()
            record = dict(
                lengths=lengths,
                parity=parity(outputs[selected], outputs["stock"], active_now),
                fresh={},
            )
            for arm in ("stock", selected):
                out, audit = fresh(ua, fixture, arm)
                record["fresh"][arm] = dict(
                    parity=parity(outputs[arm], out, active_now), audit=audit
                )
            result["length_replays"].append(record)
    finally:
        publish_lengths(fixture, original)
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    for arm in ("stock", selected):
        parity(outputs[arm], initial[arm], active)
    torch.testing.assert_close(
        snapshot["q"], call["q"].view(torch.uint8), atol=0, rtol=0
    )
    for name in ("k", "v"):
        torch.testing.assert_close(
            snapshot[name],
            call[name].view(torch.uint8)[fixture["owned"]],
            atol=0,
            rtol=0,
        )
    torch.testing.assert_close(snapshot["table"], call["block_table"], atol=0, rtol=0)
    torch.testing.assert_close(snapshot["lengths"], call["seqused_k"], atol=0, rtol=0)
    result.update(
        status="pass",
        initial_capture_exact=True,
        restored_exact=True,
        storage=storage_record(call),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--power-jsonl", required=True, type=Path)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    assert os.environ["TWIN_BUSY"] == "0", "Requires an exclusive controller 1x lane"
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250"
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(
        brief="v1",
        amendment=1,
        completed=False,
        nomination_allowed=False,
        aiter_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gpu=os.environ["HIP_VISIBLE_DEVICES"],
        twin_busy=0,
        fixture_contract="unit-qkv-descales-mathematical-sinks-output-saturation",
        stock_sink_diagnostics=[],
        correctness=[],
        blocks=[],
        idle=[],
    )

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    with torch.no_grad(), PowerSampler(args.power_jsonl):
        for nonunit in (False, True):
            result["active_sink_diagnostic"] = dict(nonunit=nonunit)
            save()
            result["stock_sink_diagnostics"].append(
                stock_sink_diagnostic(ua, nonunit=nonunit)
            )
            result.pop("active_sink_diagnostic")
            save()
        for slots, live, maximum, edges in (
            (168, 14, 2049, True),
            (48, 14, 2049, True),
            (168, 168, 32768, False),
            (48, 44, 131072, False),
        ):
            for fp8out, shift in FORMATS:
                for length_dtype in (torch.int32, torch.int64):
                    for sinks in (False, True):
                        identity = dict(
                            slots=slots,
                            live=live,
                            maximum=maximum,
                            edges=edges,
                            fp8out=fp8out,
                            shift=shift,
                            length_dtype=str(length_dtype),
                            sinks=sinks,
                            strided=edges,
                        )
                        result["active_correctness_case"] = identity
                        save()
                        for input_std in INPUT_STDS:
                            identity["input_std"] = input_std
                            result["active_correctness_case"] = dict(identity)
                            save()
                            fixture = make_fixture(
                                slots,
                                live,
                                maximum,
                                edges=edges,
                                fp8out=fp8out,
                                shift=shift,
                                length_dtype=length_dtype,
                                sinks=sinks,
                                strided=edges,
                                input_std=input_std,
                            )
                            try:
                                record = validate(ua, fixture, "narrow")
                            except Exception as error:
                                result["failed_correctness_case"] = dict(
                                    **identity,
                                    error_type=type(error).__name__,
                                    error=str(error),
                                )
                                save()
                                raise
                            result["correctness"].append(dict(**identity, **record))
                            result.pop("active_correctness_case")
                            save()
                            del fixture
        for point, slots, live, maximum in (
            ("tp2-32k", 168, 168, 32768),
            ("tp2-128k", 48, 44, 131072),
        ):
            fixture = make_fixture(slots, live, maximum, fp8out=True)
            controls = {}
            for selected in ("stock", *TIMING_NAMES):
                out = torch.empty_like(fixture["call"]["out"])
                audit = []

                def work(call=fixture["call"], target=out):
                    for _ in range(18):
                        ua.unified_attention(**{**call, "out": target})

                with steer(ua, selected, audit):
                    graph, buffers = sweep.capture(work, 3)
                controls[selected] = dict(
                    graph=graph, buffers=buffers, out=out, audit=audit
                )
            start = time.time()
            time.sleep(8)
            result["idle"].append(
                dict(
                    point=point,
                    after=False,
                    start_epoch_s=start,
                    end_epoch_s=time.time(),
                )
            )
            for round_id, name, phase in schedule(TIMING_NAMES, 2):
                selected = name if phase == "candidate" else "stock"
                prelaunch_guard(fixture)
                timing = measure(controls[selected]["graph"], 18, 6, 2.0)
                expected, audit = fresh(ua, fixture, "stock")
                gate = parity(controls[selected]["out"], expected, active_mask(fixture))
                result["blocks"].append(
                    dict(
                        point=point,
                        round=round_id,
                        candidate=name,
                        phase=phase,
                        selected=selected,
                        timing=timing,
                        output_gate=gate,
                        audit=controls[selected]["audit"],
                        reference_audit=audit,
                        useful_kv_bytes=live * 127 * 4 * 64 * 2,
                    )
                )
                save()
            start = time.time()
            time.sleep(8)
            result["idle"].append(
                dict(
                    point=point,
                    after=True,
                    start_epoch_s=start,
                    end_epoch_s=time.time(),
                )
            )
            save()
            del controls, fixture
    assert (
        len(result["correctness"]) == 160
        and len(result["blocks"]) == 24
        and len(result["idle"]) == 4
    )
    result["completed"] = True
    save()
    print(
        json.dumps(
            dict(completed=True, correctness=160, blocks=24, nomination_allowed=False)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
