"""BRIEF.md v1 + Amendment1: stock-split2-preserving direct BF16 output in repeated A/B/A.

Controller schedules an exclusive 1x lane. All kernels compile and pass checks
before timing. Epoch bounds permit per-block power/clock alignment.
"""

import argparse
import importlib
import json
import os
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
from ow_bench.attention_decode_sweep import (
    capture,
    check,
    graph_correctness,
    load_attention_reference,
    reference,
    steer as base_steer,
)


def choices(point):
    return [
        dict(name="stock-control", producer="default", stock_atol=0.0, stock_rtol=0.0),
        dict(
            name="direct-output",
            producer="default",
            direct_output=True,
            candidate_fp8_p=True,
            stock_atol=0.015 if point == "tp2-32k" else 0.0,
            stock_rtol=0.01 if point == "tp2-32k" else 0.0,
        ),
    ]


def publish_edge_pages(call, lengths, mappings):
    """Restore live mappings before publishing lengths; poison absent entries."""
    table = call["block_table"]
    page_size = call["k"].shape[1]
    counts = torch.tensor(lengths, dtype=torch.int64, device=table.device)
    counts = triton.cdiv(counts, page_size)
    active = (
        torch.arange(table.shape[1], device=table.device)[None, :] < counts[:, None]
    )
    table[: len(lengths)].copy_(torch.where(active, mappings[: len(lengths)], -1))
    table[len(lengths) :].fill_(-1)


def make_edge_case(*args, page_mappings=None, **kwargs):
    """Poison absent pages and cross odd page counts during captured replay."""
    call, lengths = make_large_case(*args, **kwargs)
    if not kwargs.get("edges"):
        return call, lengths
    lengths[:] = [2049, 63, 65, 127, 129, 257, 1, 7]
    call["seqused_k"][: len(lengths)] = torch.tensor(
        lengths, dtype=call["seqused_k"].dtype, device=call["q"].device
    )
    # Page zero is a reserved NaN page. Valid page-zero mappings move to
    # an unused page between the low and high live cache regions.
    replacement = call["k"].shape[0] // 2
    table = call["block_table"]
    table.copy_(torch.where(table == 0, replacement, table))
    for name in ("k", "v"):
        call[name][replacement].copy_(call[name][0])
        call[name][0].view(torch.uint8).fill_(0x7F)
    mappings = table.clone()
    if page_mappings is not None:
        page_mappings["table"] = mappings
    publish_edge_pages(call, lengths, mappings)
    return call, lengths


def edge_correctness(
    ua,
    row,
    fp8,
    ref_paged_attn,
    *,
    use_sinks=True,
    seq_lens_dtype=torch.int64,
    padded_slots=160,
):
    row = dict(row, poison_partials=True)
    page_mappings = {}

    def make_case(*args, **kwargs):
        return make_edge_case(*args, page_mappings=page_mappings, **kwargs)

    def prepare_replay(call, lengths):
        publish_edge_pages(call, lengths, page_mappings["table"])

    with patch.object(sweep, "make_case", make_case), patch.object(
        sweep, "steer", steer
    ):
        result = graph_correctness(
            ua,
            row,
            fp8,
            ref_paged_attn,
            use_sinks=use_sinks,
            padded_slots=padded_slots,
            seq_lens_dtype=seq_lens_dtype,
            prepare_replay=prepare_replay,
        )
    result.update(
        absent_page_table_sentinel=-1,
        reserved_page_zero_nan=True,
        buffers_poisoned=True,
        partial_scratch_poisoned=not (
            bool(row.get("direct_output")) and padded_slots == 160
        ),
    )
    return result


class LaunchAudit:
    """Observe the actual public-wrapper producer launch without launching twice."""

    def __init__(self, kernel, row, observed):
        self.kernel, self.row, self.observed = kernel, row, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(*args, **kwargs):
            keys = (
                "TILE_SIZE",
                "OUTPUT_DIRECT",
                "INTERNAL_SEGMENTS",
                "NUM_OUTPUT_TOKENS",
                "output_stride_0",
                "output_stride_1",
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
                "seq_lens_dtype",
            )
            actual = dict(
                grid=list(grid),
                **{
                    key: kwargs.get(key, 64) if key == "TILE_SIZE" else kwargs[key]
                    for key in keys
                    if key != "seq_lens_dtype"
                },
                seq_lens_dtype=str(kwargs["seq_lens_ptr"].dtype),
                output_shape=list(kwargs["segm_output_ptr"].shape),
                output_dtype=str(kwargs["segm_output_ptr"].dtype),
                partial_stats_present=(
                    kwargs["segm_max_ptr"] is not None
                    and kwargs["segm_expsum_ptr"] is not None
                ),
            )
            assert kwargs["seq_lens_ptr"].dtype in (torch.int32, torch.int64), actual
            assert actual["TILE_SIZE"] == 64, actual
            direct = (
                bool(self.row.get("direct_output"))
                and kwargs["seq_lens_ptr"].numel() == 168
            )
            assert actual["OUTPUT_DIRECT"] == direct, actual
            assert actual["INTERNAL_SEGMENTS"] == (2 if direct else 1), actual
            if direct:
                assert actual["NUM_SEGMENTS_PER_SEQ"] == 1, actual
                assert (
                    actual["NUM_OUTPUT_TOKENS"] == kwargs["query_ptr"].shape[0]
                ), actual
                assert kwargs["segm_output_ptr"].dtype == torch.bfloat16, actual
                assert (
                    kwargs["segm_output_ptr"].shape == kwargs["query_ptr"].shape
                ), actual
                assert (
                    kwargs["segm_max_ptr"] is None and kwargs["segm_expsum_ptr"] is None
                ), actual
                assert actual["output_stride_0"] == kwargs["segm_output_ptr"].stride(
                    0
                ), actual
                assert actual["output_stride_1"] == kwargs["segm_output_ptr"].stride(
                    1
                ), actual
            else:
                assert actual["NUM_OUTPUT_TOKENS"] == 0, actual
                assert kwargs["segm_output_ptr"].dtype == torch.float32, actual
                assert (
                    actual["output_stride_0"] == actual["output_stride_1"] == 0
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
            if self.row.get("poison_partials"):
                names = (
                    ("segm_output_ptr",)
                    if direct
                    else ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr")
                )
                for name in names:
                    kwargs[name].fill_(float("nan"))
            return launch(*args, **kwargs)

        return audited


class MergeAudit:
    """Observe the effective split tile in the actual Gluon merge launch."""

    def __init__(self, kernel, row, observed):
        self.kernel, self.row, self.observed = kernel, row, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(*args, **kwargs):
            actual = dict(
                grid=list(grid), segments=kwargs["S"], tile=kwargs["TILE_SIZE"]
            )
            assert actual["tile"] == 64, actual
            record = self.observed.setdefault(
                "harness:merge_launch", dict(calls=0, unique_launches=[])
            )
            record["calls"] += 1
            if actual not in record["unique_launches"]:
                record["unique_launches"].append(actual)
            return launch(*args, **kwargs)

        return audited


@contextmanager
def steer(ua, row, observed):
    with base_steer(ua, row, observed), patch.object(
        ua, "_UA_PRIMARY_DECODE_SPLIT", True
    ), patch.object(
        ua, "_UA_PRIMARY_DECODE_DIRECT", bool(row.get("direct_output"))
    ), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        LaunchAudit(ua.kernel_unified_attention_decode_2h, row, observed),
    ), patch.object(
        ua,
        "_reduce_segments_kernel_gfx1250",
        MergeAudit(ua._reduce_segments_kernel_gfx1250, row, observed),
    ):
        yield


def assert_launch(stock_segments, row, observed):
    direct = bool(row.get("direct_output")) and stock_segments == 2
    split = 1 if direct else stock_segments
    assert observed["triton:kv_split"]["TILE_SIZE"] == 64, observed
    section = "triton:attn_decode_2h"
    assert section in observed, observed
    if "stages" in row:
        assert observed[section]["num_stages"] == row["stages"], observed
    audit = observed["harness:producer_launch"]
    assert audit["calls"] > 0 and len(audit["unique_launches"]) == 1, observed
    actual = audit["unique_launches"][0]
    assert actual["NUM_SEGMENTS_PER_SEQ"] == split, observed
    assert actual["TILE_SIZE"] == 64, observed
    assert actual["OUTPUT_DIRECT"] == direct, observed
    assert actual["INTERNAL_SEGMENTS"] == (2 if direct else 1), observed
    assert actual["num_stages"] == observed[section]["num_stages"], observed
    if direct:
        assert "harness:merge_launch" not in observed, observed
        assert actual["output_dtype"] == str(torch.bfloat16), observed
        return
    merge = observed["harness:merge_launch"]
    assert merge["calls"] > 0 and len(merge["unique_launches"]) == 1, observed
    assert merge["unique_launches"][0]["segments"] == split, observed
    assert merge["unique_launches"][0]["tile"] == actual["TILE_SIZE"], observed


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
    parser.add_argument("--idle-seconds", type=float, default=6)
    parser.add_argument("--secondary-pad-slots", type=int, default=4)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--power-json", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.rounds,
            args.graph_calls,
            args.repeats,
            args.sample_seconds,
            args.idle_seconds,
        )
        <= 0
    ):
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
        kind="attention_direct_output",
        base="B8/base1205",
        baseline_aiter="284f354d380744cb628b42c8f68e1871acb7393d",
        direct_internal_segments=2,
        primary_direct=True,
        primary_split=2,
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
        idle_windows=[],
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
            stock_segments = (8 if pad else 16) if point == "tp2-128k" else 2
            expected_slots = batch + pad
            kwargs, lengths = make_large_case(
                batch, context, e4m3_dtype, padded_slots=pad, seq_lens_dtype=torch.int64
            )
            ref = reference(kwargs, lengths, ref_paged_attn)
            stock = {
                "name": "stock",
                "producer": "default",
                "stock_atol": 0.0,
                "stock_rtol": 0.0,
            }
            with steer(ua, stock, {}):
                ua.unified_attention(**kwargs)
            check(kwargs["out"], ref, atol=0.15, rtol=0.15)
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
                        validation["correctness_ref"] = check(
                            call_kwargs["out"], ref, atol=0.15, rtol=0.15
                        )
                        validation["difference_stock"] = check(
                            call_kwargs["out"],
                            stock_out,
                            atol=row["stock_atol"],
                            rtol=row["stock_rtol"],
                            max_relative_rms=0.02,
                        )

                        def call_many(local_kwargs=call_kwargs):
                            for _ in range(args.graph_calls):
                                ua.unified_attention(**local_kwargs)
                            return local_kwargs["out"]

                        graph, buffers = capture(call_many, 3)
                    assert_launch(stock_segments, row, observed)
                    call_kwargs["out"].fill_(float("nan"))
                    graph.replay()
                    validation["captured_correctness_ref"] = check(
                        call_kwargs["out"], ref, atol=0.15, rtol=0.15
                    )
                    validation["captured_difference_stock"] = check(
                        call_kwargs["out"],
                        stock_out,
                        atol=row["stock_atol"],
                        rtol=row["stock_rtol"],
                        max_relative_rms=0.02,
                    )
                    validation["launch_configs"] = observed
                    validation["graph_correctness"] = edge_correctness(
                        ua,
                        row,
                        e4m3_dtype,
                        ref_paged_attn,
                        padded_slots=expected_slots - 8,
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
            torch.cuda.synchronize()
            idle = dict(point=point, position="before", start_epoch_s=time.time())
            time.sleep(args.idle_seconds)
            idle["end_epoch_s"] = time.time()
            result["idle_windows"].append(idle)
            save()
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
                    block["correctness_ref"] = check(
                        outputs[actual], ref, atol=0.15, rtol=0.15
                    )
                    block["difference_stock"] = check(
                        outputs[actual],
                        stock_out,
                        atol=next(
                            (r["stock_atol"] for r in rows if r["name"] == actual), 0.0
                        ),
                        rtol=next(
                            (r["stock_rtol"] for r in rows if r["name"] == actual), 0.0
                        ),
                        max_relative_rms=0.02,
                    )
                    block["status"] = "pass"
                except Exception as exc:
                    block.update(error_type=type(exc).__name__, error=str(exc))
                    if "illegal memory access" in str(exc).lower():
                        save()
                        raise
                print(json.dumps(block), flush=True)
                save()
            torch.cuda.synchronize()
            idle = dict(point=point, position="after", start_epoch_s=time.time())
            time.sleep(args.idle_seconds)
            idle["end_epoch_s"] = time.time()
            result["idle_windows"].append(idle)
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
