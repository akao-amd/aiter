"""BRIEF.md v1 + Amendment1: static KV address work in repeated A/B/A.

Controller schedules an exclusive 1x lane. All kernels compile and pass checks
before timing. Epoch bounds permit per-block power/clock alignment.
"""

import argparse
import importlib
import json
import math
import os
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import triton

from ow_bench import attention_decode_sweep as sweep
from ow_bench.power_sample import PowerSampler
from ow_bench.attention_decode_sweep import (
    capture,
    check,
    graph_correctness,
    load_attention_reference,
    make_case,
    reference,
    steer as base_steer,
)


def choices(point):
    rows = [{"name": "stock-control", "producer": "default"}]
    rows.extend(
        [
            {"name": "static-default", "producer": "default", "static_strides": True},
            {
                "name": "static-stages2",
                "producer": "2h",
                "static_strides": True,
                "stages": 2,
            },
        ]
    )
    if point == "tp2-32k":
        rows.append(
            {
                "name": "static-split2",
                "producer": "2h",
                "static_strides": True,
                "segments": 2,
            }
        )
    else:
        rows.append(
            {
                "name": "static-split16",
                "producer": "2h",
                "static_strides": True,
                "segments": 16,
            }
        )
    for row in rows:
        row["stock_atol"] = 0.015 if "segments" in row else 1e-4
    return rows


def make_large_case(*args, kv_storage_gib=3, **kwargs):
    """Map live pages into the bottom and top of a >2 GiB KV allocation."""
    call, lengths = make_case(*args, **kwargs)
    active_pages = call["k"].shape[0]
    bytes_per_page = call["k"][0].numel() * call["k"].element_size()
    pool_pages = max(
        active_pages, triton.cdiv(int(kv_storage_gib * 2**30), bytes_per_page)
    )
    lower = active_pages // 2
    upper = pool_pages - (active_pages - lower)
    for name in ("k", "v"):
        old = call[name]
        pool = torch.empty(
            (pool_pages, *old.shape[1:]), dtype=old.dtype, device=old.device
        )
        pool[:lower].copy_(old[:lower])
        pool[upper:].copy_(old[lower:])
        call[name] = pool
    table = call["block_table"]
    table.copy_(torch.where(table >= lower, table + upper - lower, table))
    assert call["k"].untyped_storage().nbytes() > 2**31
    assert call["v"].untyped_storage().nbytes() > 2**31
    assert int(table.max()) * bytes_per_page > 2**31
    return call, lengths


def storage_record(kwargs):
    return dict(
        bytes_per_kv_tensor=kwargs["k"].untyped_storage().nbytes(),
        max_live_page_offset_bytes=int(kwargs["block_table"].max())
        * kwargs["k"].stride(0),
        kv_strides=list(kwargs["k"].stride()),
        live_queries=kwargs["q"].shape[0],
        metadata_slots=kwargs["seqused_k"].numel(),
    )


class LaunchAudit:
    """Observe the actual public-wrapper producer launch without launching twice."""

    def __init__(self, kernel, row, observed):
        self.kernel, self.row, self.observed = kernel, row, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(*args, **kwargs):
            keys = (
                "STATIC_KV_STRIDES",
                "NUM_SEGMENTS_PER_SEQ",
                "num_query_heads",
                "stride_k_cache_0",
                "stride_k_cache_1",
                "stride_v_cache_0",
                "stride_v_cache_1",
                "num_warps",
                "num_stages",
                "waves_per_eu",
                "IS_Q_FP8",
                "USE_SINKS",
            )
            actual = dict(grid=list(grid), **{key: kwargs[key] for key in keys})
            assert actual["STATIC_KV_STRIDES"] == bool(
                self.row.get("static_strides")
            ), actual
            assert actual["num_query_heads"] == 32 and actual["IS_Q_FP8"], actual
            assert tuple(grid) == (
                2,
                kwargs["seq_lens_ptr"].numel(),
                actual["NUM_SEGMENTS_PER_SEQ"],
            ), actual
            for cache in ("k", "v"):
                assert actual[f"stride_{cache}_cache_0"] == 16384, actual
                assert actual[f"stride_{cache}_cache_1"] == 256, actual
            record = self.observed.setdefault(
                "harness:producer_launch", dict(calls=0, unique_launches=[])
            )
            record["calls"] += 1
            if actual not in record["unique_launches"]:
                record["unique_launches"].append(actual)
            return launch(*args, **kwargs)

        return audited


@contextmanager
def steer(ua, row, observed):
    with base_steer(ua, row, observed), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        LaunchAudit(ua.kernel_unified_attention_decode_2h, row, observed),
    ):
        yield


def schedule(names, rounds):
    return [
        (round_id, name, phase)
        for round_id in range(rounds)
        for name in (names if round_id % 2 == 0 else names[::-1])
        for phase in ("before", "candidate", "after")
    ]


def event_samples(graph, calls, repeats, inner):
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    start = time.time()
    for begin, end in pairs:
        begin.record()
        for _ in range(inner):
            graph.replay()
        end.record()
    torch.cuda.synchronize()
    end_epoch = time.time()
    elapsed_ms = [begin.elapsed_time(end) for begin, end in pairs]
    samples = [ms * 1000 / inner / calls for ms in elapsed_ms]
    if not all(math.isfinite(value) and value > 0 for value in samples):
        raise RuntimeError("invalid event timing")
    return {
        "samples_us": samples,
        "median_us": statistics.median(samples),
        "start_epoch_s": start,
        "end_epoch_s": end_epoch,
        "graph_calls": calls,
        "inner": inner,
        "total_calls": repeats * inner * calls,
        "event_ms": sum(elapsed_ms),
    }


def measure(graph, calls, repeats, sample_seconds):
    probe = event_samples(graph, calls, 3, 4)
    inner = max(1, math.ceil(sample_seconds * 1e6 / (probe["median_us"] * calls)))
    return event_samples(graph, calls, repeats, inner)


def assert_launch(stock_segments, row, observed):
    split = observed["triton:kv_split"]["NUM_SEGMENTS"]
    assert split == row.get("segments", stock_segments), observed
    assert observed["triton:kv_split"]["TILE_SIZE"] == 64, observed
    assert "triton:attn_decode_2h" in observed, observed
    if "stages" in row:
        assert (
            observed["triton:attn_decode_2h"]["num_stages"] == row["stages"]
        ), observed
    audit = observed["harness:producer_launch"]
    assert audit["calls"] > 0 and len(audit["unique_launches"]) == 1, observed
    actual = audit["unique_launches"][0]
    assert actual["NUM_SEGMENTS_PER_SEQ"] == split, observed
    assert actual["STATIC_KV_STRIDES"] == bool(row.get("static_strides")), observed
    assert (
        actual["num_stages"] == observed["triton:attn_decode_2h"]["num_stages"]
    ), observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--points",
        nargs="+",
        choices=("tp2-32k", "tp2-128k"),
        default=["tp2-32k", "tp2-128k"],
    )
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--graph-calls", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--sample-seconds", type=float, default=1)
    parser.add_argument("--secondary-pad-slots", type=int, default=4)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--power-json", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.graph_calls, args.repeats, args.sample_seconds) <= 0:
        parser.error("timing counts/durations must be positive")
    if args.secondary_pad_slots not in (0, 4):
        parser.error("secondary padding must be 0 (direct44) or 4 (serving48)")
    rows_by_point = {point: choices(point) for point in args.points}
    if args.list:
        print(
            json.dumps(
                dict(
                    brief="v1",
                    rows=rows_by_point,
                    schedule={
                        p: schedule([r["name"] for r in rs], args.rounds)
                        for p, rs in rows_by_point.items()
                    },
                ),
                indent=2,
            )
        )
        return
    if args.json is None:
        parser.error("--json is required")
    if args.json.exists():
        raise FileExistsError("Use a new JSON path to preserve earlier results")
    if not torch.cuda.is_available():
        raise RuntimeError("controller-scheduled GPU is required")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    from aiter.ops.triton.utils.types import e4m3_dtype

    assert ua.DEVICE_ARCH == "gfx1250"
    ref_paged_attn = load_attention_reference().ref_paged_attn
    power_json = args.power_json or args.json.with_suffix(".power.jsonl")
    result = dict(
        brief="v1",
        amendment=1,
        kind="attention_static_strides",
        base="base1204",
        triton=triton.__version__,
        torch=torch.__version__,
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        device=str(torch.cuda.get_device_properties(0)),
        visibility={
            name: os.environ.get(name)
            for name in (
                "HIP_VISIBLE_DEVICES",
                "CUDA_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
            )
        },
        expected_points=args.points,
        secondary_pad_slots=args.secondary_pad_slots,
        kv_storage_gib=3,
        power_json=str(power_json),
        expected_rows=rows_by_point,
        rounds=args.rounds,
        validations=[],
        blocks=[],
        completed=False,
        correctness_passed=False,
    )

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    with torch.no_grad(), PowerSampler(power_json), patch.object(
        sweep, "make_case", make_large_case
    ), patch.object(sweep, "steer", steer):
        for point, rows in rows_by_point.items():
            batch, context = (168, 32768) if point == "tp2-32k" else (44, 131072)
            pad = args.secondary_pad_slots if point == "tp2-128k" else 0
            stock_segments = (8 if pad else 16) if point == "tp2-128k" else 4
            kwargs, lengths = make_large_case(
                batch, context, e4m3_dtype, padded_slots=pad
            )
            ref = reference(kwargs, lengths, ref_paged_attn)
            stock = {"name": "stock", "producer": "default", "stock_atol": 1e-4}
            with steer(ua, stock, {}):
                ua.unified_attention(**kwargs)
            check(kwargs["out"], ref)
            stock_out = kwargs["out"].clone()
            graphs, outputs = {}, {}
            for row in [stock, *rows]:
                validation = dict(point=point, **row, status="fail")
                validation["kv_storage"] = storage_record(kwargs)
                result["validations"].append(validation)
                try:
                    observed = {}
                    call_kwargs = dict(kwargs, out=torch.empty_like(kwargs["out"]))
                    outputs[row["name"]] = call_kwargs["out"]
                    with steer(ua, row, observed):
                        ua.unified_attention(**call_kwargs)
                        validation["correctness_ref"] = check(call_kwargs["out"], ref)
                        validation["difference_stock"] = check(
                            call_kwargs["out"],
                            stock_out,
                            atol=row["stock_atol"],
                        )

                        def call_many(local_kwargs=call_kwargs):
                            for _ in range(args.graph_calls):
                                ua.unified_attention(**local_kwargs)
                            return local_kwargs["out"]

                        graph, buffers = capture(call_many, 3)
                    assert_launch(stock_segments, row, observed)
                    call_kwargs["out"].fill_(float("nan"))
                    graph.replay()
                    check(call_kwargs["out"], ref)
                    validation["launch_configs"] = observed
                    validation["graph_correctness"] = graph_correctness(
                        ua, row, e4m3_dtype, ref_paged_attn
                    )
                    if validation["graph_correctness"]["status"] != "pass":
                        raise AssertionError("edge/replay precision gate failed")
                    graphs[row["name"]] = (graph, buffers)
                    validation["status"] = "pass"
                except Exception as exc:
                    validation.update(error_type=type(exc).__name__, error=str(exc))
                    if "illegal memory access" in str(exc).lower():
                        save()
                        raise
                save()
                print(json.dumps(validation), flush=True)
            names = [row["name"] for row in rows if row["name"] in graphs]
            if "stock" not in graphs:
                continue
            # Establish steady streaming load after all compilation/reference work.
            measure(graphs["stock"][0], args.graph_calls, 5, 0.4)
            for round_id, name, phase in schedule(names, args.rounds):
                actual = name if phase == "candidate" else "stock"
                graph = graphs[actual][0]
                print(
                    json.dumps(
                        dict(
                            brief="v1",
                            kind="timing_start",
                            point=point,
                            round=round_id,
                            name=name,
                            phase=phase,
                            epoch_s=time.time(),
                        )
                    ),
                    flush=True,
                )
                block = dict(
                    point=point,
                    round=round_id,
                    name=name,
                    phase=phase,
                    actual=actual,
                    status="fail",
                )
                result["blocks"].append(block)
                try:
                    outputs[actual].fill_(float("nan"))
                    block.update(
                        measure(
                            graph, args.graph_calls, args.repeats, args.sample_seconds
                        )
                    )
                    block["correctness_ref"] = check(outputs[actual], ref)
                    block["status"] = "pass"
                except Exception as exc:
                    block.update(error_type=type(exc).__name__, error=str(exc))
                    if "illegal memory access" in str(exc).lower():
                        save()
                        raise
                print(json.dumps(block), flush=True)
                save()
            del graphs, outputs, kwargs, ref, stock_out
    result["completed"] = True
    result["correctness_passed"] = all(
        row["status"] == "pass" for row in [*result["validations"], *result["blocks"]]
    )
    expected = sum(len(rows) * args.rounds * 3 for rows in rows_by_point.values())
    result["blocks_complete"] = len(result["blocks"]) == expected
    save()
    if not result["correctness_passed"] or not result["blocks_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
