"""BRIEF.md v1 + Amendment1: register KV correctness and exclusive-card A/B/A.

Compare the stock NHD producer and the same split over a byte-identical 5D
cache. Gate served BF16/FP8 outputs before timing and retain power epochs.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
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
from ow_bench.power_sample import PowerSampler


def pack_pages(key, val, ids):
    helper = sweep.load_attention_reference().shuffle_kv_cache
    return helper(
        key.view(torch.uint8)[ids].view(key.dtype),
        val.view(torch.uint8)[ids].view(val.dtype),
    )


def make_fixture(
    slots,
    live,
    context,
    *,
    edges=False,
    sinks=True,
    dtype=torch.int64,
    output_fp8=False,
    output_shift=4,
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
        lengths[:] = [2049, 63, 65, 127, 129, 257, 1, 7]
        call["seqused_k"][:live].copy_(
            torch.tensor(lengths, dtype=dtype, device=call["q"].device)
        )
    # Preserve every original page before masking absent entries. Replays can
    # reactivate pages, so both formats retain those bytes for their lifetime.
    ids = mappings[:live].flatten().unique().to(torch.int64)
    packed = {}
    for name in ("k", "v"):
        old = call[name]
        pool = torch.empty(
            (old.shape[0], 4, 4, 64, 16), dtype=old.dtype, device=old.device
        )
        pool.view(torch.uint8).fill_(0x7F)
        packed[name] = pool
    for start in range(0, ids.numel(), 2048):
        chunk = ids[start : start + 2048]
        key, val = pack_pages(call["k"], call["v"], chunk)
        packed["k"].view(torch.uint8)[chunk] = key.view(torch.uint8)
        packed["v"].view(torch.uint8)[chunk] = val.view(torch.uint8)
    if output_fp8:
        call["out"] = torch.empty(
            call["out"].shape, dtype=call["q"].dtype, device=call["q"].device
        )
        assert output_shift in (2, 3, 4, 5)
        call["output_scale"] = call["v_descale"] * (2.0**-output_shift)
    fixture = dict(
        call=call, packed=packed, mappings=mappings, lengths=lengths, live=live
    )
    publish_lengths(fixture, lengths)
    return fixture


def publish_lengths(fixture, lengths):
    call = fixture["call"]
    live = fixture["live"]
    assert len(lengths) == live
    capacity = call["block_table"].shape[1] * 64
    assert all(0 < length <= capacity for length in lengths)
    counts = triton.cdiv(
        torch.tensor(lengths, dtype=torch.int64, device=call["q"].device), 64
    )
    valid = (
        torch.arange(call["block_table"].shape[1], device=call["q"].device)[None, :]
        < counts[:, None]
    )
    call["block_table"][:live].copy_(torch.where(valid, fixture["mappings"][:live], -1))
    call["block_table"][live:].fill_(-1)
    # Page mappings become valid before the nonzero length is visible.
    call["seqused_k"][:live].copy_(
        torch.tensor(lengths, dtype=call["seqused_k"].dtype, device=call["q"].device)
    )
    call["seqused_k"][live:].zero_()
    fixture["lengths"] = list(lengths)
    prelaunch_guard(fixture)


def prelaunch_guard(fixture):
    call, live = fixture["call"], fixture["live"]
    lengths = call["seqused_k"]
    counts = triton.cdiv(lengths[:live].to(torch.int64), 64)
    active = (
        torch.arange(call["block_table"].shape[1], device=lengths.device)[None, :]
        < counts[:, None]
    )
    ids = call["block_table"][:live][active]
    assert bool(((ids >= 0) & (ids < call["k"].shape[0])).all())
    assert bool((lengths[live:] == 0).all())
    assert call["out"].shape == call["q"].shape
    assert call["k"].stride(0) == call["v"].stride(0) == 16384
    assert all(
        pool.is_contiguous() and pool.stride(0) == 16384
        for pool in fixture["packed"].values()
    )
    assert call["k"].untyped_storage().nbytes() > 2**31
    assert int(ids.max()) * 16384 > 2**31


def kwargs_for(fixture, register, *, out=None, partial=False):
    call = dict(fixture["call"])
    if register:
        call.update(fixture["packed"], shuffled_kv_cache=True)
    if out is not None:
        call["out"] = out
    if partial:
        call["skip_reduce"] = True
    return call


class LaunchAudit:
    def __init__(self, kernel, register, observed):
        self.kernel, self.register, self.observed = kernel, register, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kwargs):
            slots = kwargs["seq_lens_ptr"].numel()
            live = kwargs["query_ptr"].shape[0]
            split = 2 if slots == 168 else 8
            assert tuple(grid) == (2, live if self.register else slots, split), (
                grid,
                slots,
                live,
                split,
            )
            assert kwargs["NUM_SEGMENTS_PER_SEQ"] == split
            assert kwargs["segm_output_ptr"].shape == (live, 32, split, 64)
            assert kwargs["segm_output_ptr"].dtype == torch.float32
            assert kwargs["num_warps"] == 1 and kwargs["waves_per_eu"] == 2
            assert kwargs["num_stages"] == (1 if self.register else 3)
            if self.register:
                assert (
                    kwargs["SHUFFLED"]
                    and kwargs["K_WIDTH"] == 8
                    and not kwargs["EARLY_V"]
                )
            record = dict(
                grid=list(grid),
                slots=slots,
                live=live,
                segments=split,
                register=self.register,
                seq_lens_dtype=str(kwargs["seq_lens_ptr"].dtype),
                num_stages=kwargs["num_stages"],
                num_warps=kwargs["num_warps"],
                waves_per_eu=kwargs["waves_per_eu"],
                k_width=kwargs.get("K_WIDTH", 8),
            )
            self.observed.setdefault("producer", []).append(record)
            return launch(**kwargs)

        return audited


@contextmanager
def steer(ua, register, observed):
    loader, reduce = ua.get_unified_attention_config, ua._reduce_segments_gfx1250

    def config(op, params, backend="triton", **kwargs):
        selected = loader(op, params, backend=backend, **kwargs)
        observed.setdefault("configs", {})[backend + ":" + op] = selected.copy()
        return selected

    def audited_reduce(params, output, maximum, expsum, segments, tile, **kwargs):
        wanted = 2 if params.num_seqs == 168 else 8
        assert segments == wanted and tile == 64 and output.shape[2] == wanted
        observed.setdefault("reduce", []).append(
            dict(
                segments=segments,
                tile=tile,
                output_dtype=str(params.out.dtype),
                scaled=params.output_scale is not None,
            )
        )
        return reduce(params, output, maximum, expsum, segments, tile, **kwargs)

    with patch.object(ua, "_UA_REGISTER_KV", register), patch.object(
        ua, "_UA_PRIMARY_DECODE_SPLIT", True
    ), patch.object(ua, "get_unified_attention_config", config), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        LaunchAudit(ua.kernel_unified_attention_decode_2h, False, observed),
    ), patch.object(
        ua,
        "kernel_unified_attention_decode_2h_register_kv",
        LaunchAudit(ua.kernel_unified_attention_decode_2h_register_kv, True, observed),
    ), patch.object(
        ua, "_reduce_segments_gfx1250", audited_reduce
    ):
        yield


def parity(actual, expected, *, fp8):
    a, b = actual.float(), expected.float()
    assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
    diff = a - b
    denom = b.square().mean().sqrt().item()
    rms = diff.square().mean().sqrt().item()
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


def validate_fixture(ua, fixture, *, replay=True):
    prelaunch_guard(fixture)
    fp8 = fixture["call"]["out"].dtype == ua.e4m3_dtype
    outputs, observations = {}, {}
    for register in (False, True):
        out = torch.empty_like(fixture["call"]["out"])
        observed = {}
        with steer(ua, register, observed):
            ua.unified_attention(**kwargs_for(fixture, register, out=out))
        assert observed.get("producer") and observed.get("reduce"), observed
        assert all(r["register"] == register for r in observed["producer"]), observed
        outputs[register], observations[register] = out, observed
    result = dict(
        eager=parity(outputs[True], outputs[False], fp8=fp8), launch_audits=observations
    )
    if not fp8:
        model_ref = sweep.reference(
            fixture["call"],
            fixture["lengths"],
            sweep.load_attention_reference().ref_paged_attn,
        )
        torch.testing.assert_close(
            outputs[False].float(), model_ref.float(), atol=0.15, rtol=0.15
        )
        torch.testing.assert_close(
            outputs[True].float(), model_ref.float(), atol=0.15, rtol=0.15
        )
        result["fp32_reference_repo_tolerance"] = True
    if replay:
        graphs, buffers = {}, {}
        for register in (False, True):
            observed = {}
            with steer(ua, register, observed):
                graphs[register], buffers[register] = sweep.capture(
                    lambda r=register: ua.unified_attention(
                        **kwargs_for(fixture, r, out=outputs[r])
                    ),
                    3,
                )
            assert observed.get("producer") and observed.get("reduce")
        fixture["call"]["q"].view(torch.uint8).bitwise_xor_(0x80)
        for out in outputs.values():
            out.view(torch.uint8).fill_(0x7F if fp8 else 0xFF)
        prelaunch_guard(fixture)
        for graph in graphs.values():
            graph.replay()
        torch.cuda.synchronize()
        result["replay_q_change"] = parity(outputs[True], outputs[False], fp8=fp8)
        for register in (False, True):
            eager = torch.empty_like(outputs[register])
            with steer(ua, register, {}):
                ua.unified_attention(**kwargs_for(fixture, register, out=eager))
            torch.testing.assert_close(
                outputs[register].float(), eager.float(), atol=0, rtol=0
            )
        if fixture["live"] == 8:
            for lengths in (
                [2048, 65, 127, 129, 257, 1, 7, 64],
                [2049, 63, 65, 127, 129, 257, 1, 7],
            ):
                publish_lengths(fixture, lengths)
                for graph in graphs.values():
                    graph.replay()
                torch.cuda.synchronize()
                parity(outputs[True], outputs[False], fp8=fp8)
            result["odd_page_length_replay"] = True
        fixture["call"]["q"].view(torch.uint8).bitwise_xor_(0x80)
        del graphs, buffers
    result.update(status="pass", storage=storage_record(fixture["call"]))
    return result


def timed_graph(ua, fixture, register, calls):
    output = torch.empty_like(fixture["call"]["out"])
    observed = {}

    def work():
        for _ in range(calls):
            ua.unified_attention(**kwargs_for(fixture, register, out=output))

    with steer(ua, register, observed):
        graph, buffers = sweep.capture(work, 3)
    assert observed.get("producer") and observed.get("reduce")
    assert all(row["register"] == register for row in observed["producer"])
    return dict(graph=graph, buffers=buffers, output=output, audit=observed)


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
    assert (
        args.rounds >= 2
        and args.calls > 0
        and args.repeats >= 5
        and args.sample_seconds >= 1
    )
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250"
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(
        brief="v1",
        amendment=1,
        completed=False,
        gpu=os.environ.get("HIP_VISIBLE_DEVICES"),
        twin_busy=int(os.environ.get("OW_TWIN_BUSY", "0")),
        correctness=[],
        blocks=[],
        idle=[],
    )
    assert result["twin_busy"] == 0
    result["aiter_head"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    def validate_and_record(fixture, **identity):
        # Save provenance before a numerical assertion can abort the process.
        # The original output gate still fails closed, before any timing arm.
        result["active_correctness_case"] = identity
        save()
        print(json.dumps(dict(status="validating", **identity)), flush=True)
        try:
            record = validate_fixture(ua, fixture)
        except Exception as error:
            result["failed_correctness_case"] = dict(
                **identity, error_type=type(error).__name__, error=str(error)
            )
            save()
            raise
        record.update(identity)
        result["correctness"].append(record)
        result.pop("active_correctness_case")
        save()

    save()
    with torch.no_grad(), PowerSampler(args.power_jsonl):
        for dtype in (torch.int32, torch.int64):
            for fp8, shift in ((False, 4), (True, 2), (True, 3), (True, 4), (True, 5)):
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
                    validate_and_record(
                        fixture,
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
            for fp8 in (False, True):
                fixture = make_fixture(slots, live, context, output_fp8=fp8)
                validate_and_record(fixture, point=point, output_fp8=fp8, served=True)
                controls = {
                    name: timed_graph(ua, fixture, register, args.calls)
                    for name, register in (
                        ("stock", False),
                        ("stock-control", False),
                        ("register-kv", True),
                    )
                }
                start = time.time()
                time.sleep(8)
                result["idle"].append(
                    dict(
                        point=point,
                        output_fp8=fp8,
                        start_epoch_s=start,
                        end_epoch_s=time.time(),
                    )
                )
                for round_id, name, phase in schedule(
                    ["stock-control", "register-kv"], args.rounds
                ):
                    selected = name if phase == "candidate" else "stock"
                    prelaunch_guard(fixture)
                    timing = measure(
                        controls[selected]["graph"],
                        args.calls,
                        args.repeats,
                        args.sample_seconds,
                    )
                    reference = torch.empty_like(fixture["call"]["out"])
                    with steer(ua, False, {}):
                        ua.unified_attention(
                            **kwargs_for(fixture, False, out=reference)
                        )
                    gate = parity(controls[selected]["output"], reference, fp8=fp8)
                    result["blocks"].append(
                        dict(
                            point=point,
                            output_fp8=fp8,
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
                start = time.time()
                time.sleep(8)
                result["idle"].append(
                    dict(
                        point=point,
                        output_fp8=fp8,
                        start_epoch_s=start,
                        end_epoch_s=time.time(),
                        after=True,
                    )
                )
                del controls, fixture
                torch.cuda.synchronize()
    result["completed"] = True
    save()
    print(
        json.dumps(
            dict(
                status="pass",
                correctness=len(result["correctness"]),
                blocks=len(result["blocks"]),
                completed=True,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
