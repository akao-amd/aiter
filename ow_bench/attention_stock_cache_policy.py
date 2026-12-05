"""BRIEF.md v1 + Amendment1: stock NHD cache policy, content gates and gross J."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import torch
import triton

from ow_bench import attention_decode_sweep as sweep
from ow_bench.attention_bench_utils import (
    make_large_case,
    measure,
    schedule,
    storage_record,
)
from ow_bench.attention_cache_replay import content_replay
from ow_bench.power_sample import PowerSampler

VARIANTS = ("stock-control", "k-cache", "v-cache", "kv-cache")
TIMING_NAMES = VARIANTS
FORMATS = ((False, 4), (True, 2), (True, 3), (True, 4), (True, 5))


def make_fixture(
    slots,
    live,
    context,
    *,
    edges=False,
    sinks=True,
    dtype=torch.int64,
    output_fp8=False,
    output_shift=4
):
    call, lengths = make_large_case(
        live,
        context,
        torch.float8_e4m3fn,
        edges=edges,
        use_sinks=sinks,
        padded_slots=slots - live,
        seq_lens_dtype=dtype,
    )
    mappings = call["block_table"].clone()
    if edges:
        lengths = [2049, 63, 65, 127, 129, 257, 1, 7]
    if output_fp8:
        assert output_shift in (2, 3, 4, 5)
        call["out"] = torch.empty(
            call["out"].shape, dtype=call["q"].dtype, device=call["q"].device
        )
        call["output_scale"] = call["v_descale"] * (2.0**-output_shift)
    fixture = dict(call=call, lengths=lengths, mappings=mappings, live=live)
    publish_lengths(fixture, lengths)
    return fixture


def publish_lengths(fixture, lengths):
    call, live = fixture["call"], fixture["live"]
    assert len(lengths) == live
    capacity = call["block_table"].shape[1] * 64
    assert all(0 < length <= min(capacity, call["max_seqlen_k"]) for length in lengths)
    counts = triton.cdiv(
        torch.tensor(lengths, dtype=torch.int64, device=call["q"].device), 64
    )
    active = (
        torch.arange(call["block_table"].shape[1], device=call["q"].device)[None, :]
        < counts[:, None]
    )
    call["block_table"][:live].copy_(
        torch.where(active, fixture["mappings"][:live], -1)
    )
    call["block_table"][live:].fill_(-1)
    call["seqused_k"][:live].copy_(
        torch.tensor(lengths, dtype=call["seqused_k"].dtype, device=call["q"].device)
    )
    call["seqused_k"][live:].zero_()
    fixture["lengths"] = list(lengths)
    prelaunch_guard(fixture)


def prelaunch_guard(fixture):
    call, live = fixture["call"], fixture["live"]
    lengths = call["seqused_k"]
    capacity = call["block_table"].shape[1] * 64
    assert bool(
        (
            (lengths[:live] > 0)
            & (lengths[:live] <= min(capacity, call["max_seqlen_k"]))
        ).all()
    )
    active = (
        torch.arange(call["block_table"].shape[1], device=lengths.device)[None, :]
        < triton.cdiv(lengths[:live].to(torch.int64), 64)[:, None]
    )
    ids = call["block_table"][:live][active]
    assert bool(
        ((ids >= 0) & (ids < call["k"].shape[0]) & (ids < call["v"].shape[0])).all()
    )
    assert bool((lengths[live:] == 0).all())
    assert call["q"].shape == call["out"].shape
    assert call["k"].is_contiguous() and call["v"].is_contiguous()
    assert call["k"].stride(0) == call["v"].stride(0) == 16384
    assert all(call[name].untyped_storage().nbytes() > 2**31 for name in ("k", "v"))
    assert int(ids.max()) * 16384 > 2**31


def kwargs_for(fixture, candidate=False, *, out=None, partial=False):
    call = dict(fixture["call"])
    if out is not None:
        call["out"] = out
    if partial:
        call["skip_reduce"] = True
    return call


def parity(actual, expected, *, fp8):
    a, b = actual.float(), expected.float()
    assert bool(torch.isfinite(a).all() & torch.isfinite(b).all())
    diff = a - b
    rms, denom = diff.square().mean().sqrt().item(), b.square().mean().sqrt().item()
    relative = rms / max(denom, 1e-30)
    assert math.isfinite(relative) and relative <= 0.002, (relative, rms, denom)
    if not fp8:
        torch.testing.assert_close(a, b, atol=0.015, rtol=0.01)
    return dict(
        relative_rms=relative,
        rms=rms,
        reference_rms=denom,
        max_abs=diff.abs().max().item(),
        exact_fraction=(a == b).float().mean().item(),
    )


class LaunchAudit:
    def __init__(self, kernel, variant, observed):
        self.kernel, self.variant, self.observed = kernel, variant, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kwargs):
            slots, live = kwargs["seq_lens_ptr"].numel(), kwargs["query_ptr"].shape[0]
            split = 2 if slots == 168 else 8
            assert tuple(grid) == (2, slots, split)
            assert kwargs["NUM_SEGMENTS_PER_SEQ"] == split
            assert kwargs["segm_output_ptr"].shape == (live, 32, split, 64)
            assert kwargs["segm_output_ptr"].dtype == torch.float32
            assert (
                kwargs["num_warps"],
                kwargs["num_stages"],
                kwargs["waves_per_eu"],
            ) == (1, 3, 2)
            policy = (
                "stock" if self.variant in ("stock", "stock-control") else self.variant
            )
            config = self.observed["configs"]["triton:attn_decode_2h"]
            selected = config["CACHE_VARIANTS"][policy]
            for key, value in selected.items():
                assert kwargs[key] == value
            self.observed.setdefault("producer", []).append(
                dict(
                    variant=self.variant,
                    policy=policy,
                    grid=list(grid),
                    slots=slots,
                    live=live,
                    segments=split,
                    seq_lens_dtype=str(kwargs["seq_lens_ptr"].dtype),
                    num_warps=kwargs["num_warps"],
                    num_stages=kwargs["num_stages"],
                    waves_per_eu=kwargs["waves_per_eu"],
                    k_cache_modifier=kwargs["K_CACHE_MODIFIER"],
                    v_cache_modifier=kwargs["V_CACHE_MODIFIER"],
                    scratch_dtype=str(kwargs["segm_output_ptr"].dtype),
                    scratch_shape=list(kwargs["segm_output_ptr"].shape),
                    kv_strides=[
                        kwargs["stride_k_cache_0"],
                        kwargs["stride_k_cache_1"],
                        kwargs["stride_v_cache_0"],
                        kwargs["stride_v_cache_1"],
                    ],
                )
            )
            return launch(**kwargs)

        return audited


@contextmanager
def steer(ua, variant, observed):
    assert variant in ("stock", *VARIANTS)
    loader, reduce = ua.get_unified_attention_config, ua._reduce_segments_gfx1250

    def config(op, params, backend="triton", **kwargs):
        selected = loader(op, params, backend=backend, **kwargs)
        observed.setdefault("configs", {})[backend + ":" + op] = selected.copy()
        return selected

    def audited_reduce(params, output, maximum, expsum, segments, tile, **kwargs):
        assert segments == (2 if params.num_seqs == 168 else 8) and tile == 64
        assert output.dtype == maximum.dtype == expsum.dtype == torch.float32
        observed.setdefault("reduce", []).append(
            dict(
                segments=segments,
                tile=tile,
                output_dtype=str(params.out.dtype),
                scaled=params.output_scale is not None,
            )
        )
        return reduce(params, output, maximum, expsum, segments, tile, **kwargs)

    policy = "stock" if variant in ("stock", "stock-control") else variant
    with patch.object(ua, "_UA_DECODE_CACHE_POLICY", policy), patch.object(
        ua, "_UA_PRIMARY_DECODE_SPLIT", True
    ), patch.object(ua, "get_unified_attention_config", config), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        LaunchAudit(ua.kernel_unified_attention_decode_2h, variant, observed),
    ), patch.object(
        ua, "_reduce_segments_gfx1250", audited_reduce
    ):
        yield


def flip_pool_sign(fixture, name):
    assert name in ("k", "v")
    pool = fixture["call"][name]
    assert pool.dtype == torch.float8_e4m3fn and pool.is_contiguous()
    pool.view(torch.uint8).bitwise_xor_(0x80)


def partial_parity(ua, fixture, variant):
    prelaunch_guard(fixture)
    slots, live = fixture["call"]["seqused_k"].numel(), fixture["live"]
    split = 2 if slots == 168 else 8
    for length in fixture["lengths"]:
        tiles = (length + 63) // 64
        assert tiles > ((tiles + split - 1) // split) * (split - 1)
    partials, audits = [], {}
    for selected in ("stock", variant):
        observed = {}
        with steer(ua, selected, observed):
            partials.append(ua.unified_attention(**kwargs_for(fixture, partial=True)))
        assert observed.get("producer") and not observed.get("reduce")
        audits[selected] = observed
    records = {}
    for name, shape, actual, expected in zip(
        ("acc", "max", "sum"),
        ((live, 32, split, 64), (live, 32, split), (live, 32, split)),
        partials[1],
        partials[0],
    ):
        assert tuple(actual.shape) == tuple(expected.shape) == shape
        assert actual.dtype == expected.dtype == torch.float32
        records[name] = dict(
            parity(actual, expected, fp8=True), elements=actual.numel()
        )
    return dict(comparisons=records, launch_audits=audits)


def exact_replay(ua, fixture, variant, graphs, outputs):
    audits = {}
    for selected in ("stock", variant):
        eager = torch.empty_like(outputs[selected])
        observed = {}
        with steer(ua, selected, observed):
            ua.unified_attention(**kwargs_for(fixture, out=eager))
        torch.testing.assert_close(
            outputs[selected].float(), eager.float(), atol=0, rtol=0
        )
        audits[selected] = observed
    return audits


def validate(ua, fixture, variant, *, served=False):
    prelaunch_guard(fixture)
    fp8 = fixture["call"]["out"].dtype == ua.e4m3_dtype
    outputs, audits = {}, {}
    for selected in ("stock", variant):
        out = torch.empty_like(fixture["call"]["out"])
        observed = {}
        with steer(ua, selected, observed):
            ua.unified_attention(**kwargs_for(fixture, out=out))
        assert observed.get("producer") and observed.get("reduce")
        outputs[selected], audits[selected] = out, observed
    result = dict(
        eager=parity(outputs[variant], outputs["stock"], fp8=fp8), launch_audits=audits
    )
    if not fp8:
        reference = sweep.reference(
            fixture["call"],
            fixture["lengths"],
            sweep.load_attention_reference().ref_paged_attn,
        )
        for out in outputs.values():
            torch.testing.assert_close(
                out.float(), reference.float(), atol=0.15, rtol=0.15
            )
        result["fp32_reference_repo_tolerance"] = True
    graphs, buffers = {}, {}
    for selected in ("stock", variant):
        observed = {}
        with steer(ua, selected, observed):
            graph, storage = sweep.capture(
                lambda s=selected: ua.unified_attention(
                    **kwargs_for(fixture, out=outputs[s])
                ),
                3,
            )
        graphs[selected], buffers[selected] = graph, storage
    initial_lengths = list(fixture["lengths"])
    flipped = False
    try:
        fixture["call"]["q"].view(torch.uint8).bitwise_xor_(0x80)
        flipped = True
        for out in outputs.values():
            out.view(torch.uint8).fill_(0x7F if fp8 else 0xFF)
        for graph in graphs.values():
            graph.replay()
        torch.cuda.synchronize()
        result["replay_q_change"] = parity(outputs[variant], outputs["stock"], fp8=fp8)
        result["q_replay_eager_audits"] = exact_replay(
            ua, fixture, variant, graphs, outputs
        )
        result["q_replay_vs_fresh_exact"] = True
        if fixture["live"] == 8:
            result["length_replays"] = []
            for lengths in (
                [2048, 65, 127, 129, 257, 1, 7, 64],
                [2049, 63, 65, 127, 129, 257, 1, 7],
            ):
                publish_lengths(fixture, lengths)
                for graph in graphs.values():
                    graph.replay()
                torch.cuda.synchronize()
                result["length_replays"].append(
                    dict(
                        lengths=lengths,
                        parity=parity(outputs[variant], outputs["stock"], fp8=fp8),
                        replay_eager_audits=exact_replay(
                            ua, fixture, variant, graphs, outputs
                        ),
                        replay_vs_fresh_exact=True,
                    )
                )
            result["odd_page_length_replay"] = True
    finally:
        if flipped:
            fixture["call"]["q"].view(torch.uint8).bitwise_xor_(0x80)
        publish_lengths(fixture, initial_lengths)
        torch.cuda.synchronize()
    del graphs, buffers
    result["kv_content_replay"] = content_replay(
        ua,
        fixture,
        variant,
        backend=sys.modules[__name__],
        steer=steer,
        flip_pool_sign=flip_pool_sign,
    )
    if served:
        result["partials"] = partial_parity(ua, fixture, variant)
    result.update(status="pass", storage=storage_record(fixture["call"]))
    return result


def timed_graph(ua, fixture, variant, calls):
    prelaunch_guard(fixture)
    out = torch.empty_like(fixture["call"]["out"])
    observed = {}

    def work():
        for _ in range(calls):
            ua.unified_attention(**kwargs_for(fixture, out=out))

    with steer(ua, variant, observed):
        graph, buffers = sweep.capture(work, 3)
    assert observed.get("producer") and observed.get("reduce")
    return dict(graph=graph, buffers=buffers, output=out, audit=observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--power-jsonl", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--calls", type=int, default=18)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--sample-seconds", type=float, default=2.0)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "Requires a controller-scheduled 1x lane"
    assert (args.rounds, args.calls, args.repeats, args.sample_seconds) == (
        2,
        18,
        6,
        2.0,
    )
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250"
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(
        brief="v1",
        amendment=1,
        completed=False,
        gpu=os.environ["HIP_VISIBLE_DEVICES"],
        twin_busy=int(os.environ["TWIN_BUSY"]),
        aiter_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        content_replay_sha256=hashlib.sha256(
            Path(__file__).with_name("attention_cache_replay.py").read_bytes()
        ).hexdigest(),
        content_replay_oracle="same-input-fresh-stock",
        nomination_allowed=False,
        correctness=[],
        blocks=[],
        idle=[],
    )
    assert result["twin_busy"] == 0

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    def record_validation(fixture, variant, **identity):
        result["active_correctness_case"] = dict(variant=variant, **identity)
        save()
        print(
            json.dumps(dict(status="validating", variant=variant, **identity)),
            flush=True,
        )
        try:
            record = validate(
                ua, fixture, variant, served=identity.get("served", False)
            )
        except Exception as error:
            result["failed_correctness_case"] = dict(
                variant=variant,
                **identity,
                error_type=type(error).__name__,
                error=str(error)
            )
            save()
            raise
        record.update(variant=variant, **identity)
        result["correctness"].append(record)
        result.pop("active_correctness_case")
        save()

    save()
    with torch.no_grad(), PowerSampler(args.power_jsonl):
        for dtype in (torch.int32, torch.int64):
            for fp8, shift in FORMATS:
                for sinks in (False, True):
                    fixture = make_fixture(
                        168,
                        8,
                        2049,
                        edges=True,
                        sinks=sinks,
                        dtype=dtype,
                        output_fp8=fp8,
                        output_shift=shift,
                    )
                    initial_lengths = list(fixture["lengths"])
                    for variant in VARIANTS:
                        publish_lengths(fixture, initial_lengths)
                        record_validation(
                            fixture,
                            variant,
                            edge=True,
                            output_fp8=fp8,
                            output_shift=shift,
                            sinks=sinks,
                            seq_lens_dtype=str(dtype),
                        )
                    del fixture
        for point, slots, live, context in (
            ("tp2-32k", 168, 168, 32768),
            ("tp2-128k", 48, 44, 131072),
        ):
            for fp8, shift in FORMATS:
                fixture = make_fixture(
                    slots, live, context, output_fp8=fp8, output_shift=shift
                )
                for variant in VARIANTS:
                    record_validation(
                        fixture,
                        variant,
                        served=True,
                        point=point,
                        output_fp8=fp8,
                        output_shift=shift,
                    )
                del fixture
        for point, slots, live, context in (
            ("tp2-32k", 168, 168, 32768),
            ("tp2-128k", 48, 44, 131072),
        ):
            fixture = make_fixture(
                slots, live, context, output_fp8=True, output_shift=4
            )
            controls = {}
            for variant in ("stock", *TIMING_NAMES):
                controls[variant] = timed_graph(ua, fixture, variant, args.calls)

            def idle(after=False):
                start = time.time()
                time.sleep(8)
                result["idle"].append(
                    dict(
                        point=point,
                        output_fp8=True,
                        after=after,
                        start_epoch_s=start,
                        end_epoch_s=time.time(),
                    )
                )

            idle()
            for round_id, name, phase in schedule(TIMING_NAMES, args.rounds):
                selected = name if phase == "candidate" else "stock"
                prelaunch_guard(fixture)
                timing = measure(
                    controls[selected]["graph"],
                    args.calls,
                    args.repeats,
                    args.sample_seconds,
                )
                reference = torch.empty_like(fixture["call"]["out"])
                with steer(ua, "stock", {}):
                    ua.unified_attention(**kwargs_for(fixture, False, out=reference))
                gate = parity(controls[selected]["output"], reference, fp8=True)
                result["blocks"].append(
                    dict(
                        point=point,
                        output_fp8=True,
                        output_shift=4,
                        round=round_id,
                        candidate=name,
                        phase=phase,
                        selected=selected,
                        timing=timing,
                        output_gate=gate,
                        audit=controls[selected]["audit"],
                    )
                )
                save()
            idle(after=True)
            del controls, fixture
            torch.cuda.synchronize()
    assert len(result["correctness"]) == 120 and len(result["blocks"]) == 48
    result["completed"] = True
    save()
    print(
        json.dumps(dict(status="pass", correctness=120, blocks=48, completed=True)),
        flush=True,
    )


if __name__ == "__main__":
    main()
