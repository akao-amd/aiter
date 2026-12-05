"""BRIEF.md v1 + Amendment1: bounded length indices with stock split grids and gross-J A/B/A."""

import argparse
import importlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from ow_bench import attention_decode_sweep as sweep
from ow_bench.attention_bench_utils import (
    make_large_case,
    measure,
    schedule,
    storage_record,
)
from ow_bench.attention_decode_validation import edge_correctness as validate_edges
from ow_bench.power_sample import PowerSampler

BASE = "039525f5bb02044340a11180dcc79701d8ee999d"
_base_steer = sweep.steer


def choices(point):
    return [
        dict(name="stock-control", producer="default", stock_atol=0.0, stock_rtol=0.0),
        dict(
            name="length-narrow",
            producer="default",
            length_narrow=True,
            stock_atol=0.0,
            stock_rtol=0.0,
        ),
    ]


class LaunchAudit:
    """Observe the actual public-wrapper producer and its index width."""

    def __init__(self, kernel, row, observed):
        self.kernel, self.row, self.observed = kernel, row, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kwargs):
            slots = kwargs["seq_lens_ptr"].numel()
            expected = (
                bool(self.row.get("length_narrow"))
                and kwargs["seq_lens_ptr"].dtype == torch.int64
            )
            assert kwargs["NARROW_SEQ_LENS"] == expected
            assert grid == (2, slots, kwargs["NUM_SEGMENTS_PER_SEQ"])
            assert kwargs["segm_output_ptr"].dtype == torch.float32
            assert (
                kwargs["num_warps"] == 1
                and kwargs["num_stages"] == 3
                and kwargs["waves_per_eu"] == 2
            )
            actual = dict(
                grid=list(grid),
                TILE_SIZE=64,
                NUM_SEGMENTS_PER_SEQ=kwargs["NUM_SEGMENTS_PER_SEQ"],
                NARROW_SEQ_LENS=kwargs["NARROW_SEQ_LENS"],
                seq_lens_dtype=str(kwargs["seq_lens_ptr"].dtype),
                num_query_heads=kwargs["num_query_heads"],
                IS_Q_FP8=kwargs["IS_Q_FP8"],
                num_warps=kwargs["num_warps"],
                num_stages=kwargs["num_stages"],
                waves_per_eu=kwargs["waves_per_eu"],
                USE_SINKS=kwargs["USE_SINKS"],
                output_shape=list(kwargs["segm_output_ptr"].shape),
                output_dtype=str(kwargs["segm_output_ptr"].dtype),
                kv_strides=[
                    kwargs["stride_k_cache_0"],
                    kwargs["stride_k_cache_1"],
                    kwargs["stride_v_cache_0"],
                    kwargs["stride_v_cache_1"],
                ],
            )
            record = self.observed.setdefault(
                "harness:producer_launch", dict(calls=0, unique_launches=[])
            )
            record["calls"] += 1
            if actual not in record["unique_launches"]:
                record["unique_launches"].append(actual)
            if self.row.get("poison_partials"):
                for name in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"):
                    kwargs[name].fill_(float("nan"))
            return launch(**kwargs)

        return audited


class MergeAudit:
    def __init__(self, kernel, observed):
        self.kernel, self.observed = kernel, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kwargs):
            actual = dict(
                grid=list(grid),
                segments=kwargs["S"],
                tile=kwargs["TILE_SIZE"],
                output_dtype=str(kwargs["output_ptr"].dtype),
                output_shape=list(kwargs["output_ptr"].shape),
                output_scale=kwargs["out_scale_ptr"] is not None,
                IS_FP8_OUT=kwargs["IS_FP8_OUT"],
            )
            record = self.observed.setdefault(
                "harness:merge_launch", dict(calls=0, unique_launches=[])
            )
            record["calls"] += 1
            if actual not in record["unique_launches"]:
                record["unique_launches"].append(actual)
            return launch(**kwargs)

        return audited


@contextmanager
def steer(ua, row, observed):
    with _base_steer(ua, row, observed), patch.object(
        ua, "_UA_PRIMARY_DECODE_SPLIT", True
    ), patch.object(
        ua, "_UA_NARROW_DECODE_LENGTHS", bool(row.get("length_narrow"))
    ), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        LaunchAudit(ua.kernel_unified_attention_decode_2h, row, observed),
    ), patch.object(
        ua,
        "_reduce_segments_kernel_gfx1250",
        MergeAudit(ua._reduce_segments_kernel_gfx1250, observed),
    ):
        yield


def assert_launch(split, row, observed):
    producer = observed["harness:producer_launch"]
    merge = observed["harness:merge_launch"]
    assert producer["calls"] > 0 and len(producer["unique_launches"]) == 1
    assert merge["calls"] > 0 and len(merge["unique_launches"]) == 1
    actual = producer["unique_launches"][0]
    assert (
        actual["NUM_SEGMENTS_PER_SEQ"]
        == merge["unique_launches"][0]["segments"]
        == split
    )
    assert actual["TILE_SIZE"] == merge["unique_launches"][0]["tile"] == 64
    assert actual["NARROW_SEQ_LENS"] == (
        bool(row.get("length_narrow")) and actual["seq_lens_dtype"] == "torch.int64"
    )
    assert actual["kv_strides"] == [16384, 256, 16384, 256]


def edge_correctness(ua, row, fp8, ref, **kwargs):
    return validate_edges(ua, row, fp8, ref, steer=steer, **kwargs)


def output_case(call, output_format, shift):
    if output_format == "fp8":
        call = dict(
            call,
            out=torch.empty_like(call["q"]),
            output_scale=torch.tensor(
                2.0**-shift, dtype=torch.float32, device=call["q"].device
            ),
        )
    return call


def dequant_output(output, call):
    return (
        output.float()
        if call.get("output_scale") is None
        else output.float() * call["output_scale"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("bf16", "fp8"), default="bf16")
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
    rows_by_point = {p: choices(p) for p in args.points}
    if args.list:
        print(
            json.dumps(
                dict(
                    brief="v1",
                    format=args.format,
                    rows=rows_by_point,
                    schedule={
                        p: schedule([r["name"] for r in rows], args.rounds)
                        for p, rows in rows_by_point.items()
                    },
                )
            )
        )
        return
    if args.json is None:
        parser.error("--json is required")
    if args.json.exists():
        raise FileExistsError("Use a fresh JSON path")
    if not torch.cuda.is_available():
        raise RuntimeError("controller-scheduled GPU is required")
    torch.cuda.set_device(0)
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250"
    ref = sweep.load_attention_reference().ref_paged_attn
    power = args.power_json or args.json.with_suffix(".power.jsonl")
    result = dict(
        brief="v1",
        amendment=1,
        kind="attention_length_narrow",
        base="B10",
        baseline_aiter=BASE,
        output_format=args.format,
        output_scale_shifts={"tp2-32k": 6, "tp2-128k": 2},
        edge_output_format="bf16",
        fp8_edge_tests="test_strided_edge_capture and test_backed_empty_rows_become_live_in_same_graph",
        primary_split=2,
        secondary_pad_slots=4,
        expected_points=args.points,
        expected_rows=rows_by_point,
        rounds=args.rounds,
        triton=importlib.import_module("triton").__version__,
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        power_json=str(power),
        validations=[],
        blocks=[],
        idle_windows=[],
        completed=False,
        correctness_passed=False,
        blocks_complete=False,
    )

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    with torch.no_grad(), PowerSampler(power):
        for point, rows in rows_by_point.items():
            batch, context, pad, split, shift = (
                (168, 32768, 0, 2, 6) if point == "tp2-32k" else (44, 131072, 4, 8, 2)
            )
            call, lengths = make_large_case(
                batch,
                context,
                ua.e4m3_dtype,
                padded_slots=pad,
                seq_lens_dtype=torch.int64,
            )
            sweep.validate_edge_pages(call, lengths)
            fp32 = sweep.reference(call, lengths, ref)
            call = output_case(call, args.format, shift)
            stock = dict(
                name="stock", producer="default", stock_atol=0.0, stock_rtol=0.0
            )
            with steer(ua, stock, {}):
                ua.unified_attention(**call)
            sweep.check(dequant_output(call["out"], call), fp32, atol=0.15, rtol=0.15)
            stock_out = call["out"].clone()
            graphs, outputs = {}, {}
            for row in [stock, *rows]:
                validation = dict(
                    point=point,
                    **row,
                    status="fail",
                    kv_storage=storage_record(call),
                    output_dtype=str(call["out"].dtype),
                    output_shape=list(call["out"].shape),
                    output_scale=call.get("output_scale") is not None,
                )
                result["validations"].append(validation)
                try:
                    observed = {}
                    local = dict(call, out=torch.empty_like(call["out"]))
                    outputs[row["name"]] = local["out"]
                    with steer(ua, row, observed):
                        ua.unified_attention(**local)
                        validation["correctness_ref"] = sweep.check(
                            dequant_output(local["out"], local),
                            fp32,
                            atol=0.15,
                            rtol=0.15,
                        )
                        validation["difference_stock"] = sweep.check(
                            local["out"],
                            stock_out,
                            atol=0,
                            rtol=0,
                            max_relative_rms=0.02,
                        )

                        def many(local=local):
                            for _ in range(args.graph_calls):
                                ua.unified_attention(**local)
                            return local["out"]

                        graph, buffers = sweep.capture(many, 3)
                    assert_launch(split, row, observed)
                    local["out"].fill_(float("nan"))
                    graph.replay()
                    validation["captured_correctness_ref"] = sweep.check(
                        dequant_output(local["out"], local), fp32, atol=0.15, rtol=0.15
                    )
                    validation["captured_difference_stock"] = sweep.check(
                        local["out"], stock_out, atol=0, rtol=0, max_relative_rms=0.02
                    )
                    validation["launch_configs"] = observed
                    validation["graph_correctness"] = edge_correctness(
                        ua, row, ua.e4m3_dtype, ref, padded_slots=batch + pad - 8
                    )
                    assert validation["graph_correctness"]["status"] == "pass"
                    graphs[row["name"]] = (graph, buffers)
                    validation["status"] = "pass"
                except Exception as error:
                    validation.update(error_type=type(error).__name__, error=str(error))
                    save()
                    raise
                save()
                print(json.dumps(validation), flush=True)
            torch.cuda.synchronize()
            window = dict(point=point, position="before", start_epoch_s=time.time())
            time.sleep(args.idle_seconds)
            window["end_epoch_s"] = time.time()
            result["idle_windows"].append(window)
            measure(graphs["stock"][0], args.graph_calls, 5, 0.4)
            for round_id, name, phase in schedule(
                [r["name"] for r in rows], args.rounds
            ):
                actual = name if phase == "candidate" else "stock"
                block = dict(
                    point=point,
                    round=round_id,
                    name=name,
                    phase=phase,
                    actual=actual,
                    status="fail",
                )
                result["blocks"].append(block)
                save()
                outputs[actual].fill_(float("nan"))
                block.update(
                    measure(
                        graphs[actual][0],
                        args.graph_calls,
                        args.repeats,
                        args.sample_seconds,
                    )
                )
                block["correctness_ref"] = sweep.check(
                    dequant_output(outputs[actual], call), fp32, atol=0.15, rtol=0.15
                )
                block["difference_stock"] = sweep.check(
                    outputs[actual], stock_out, atol=0, rtol=0, max_relative_rms=0.02
                )
                block["status"] = "pass"
                print(json.dumps(block), flush=True)
                save()
            torch.cuda.synchronize()
            window = dict(point=point, position="after", start_epoch_s=time.time())
            time.sleep(args.idle_seconds)
            window["end_epoch_s"] = time.time()
            result["idle_windows"].append(window)
            del graphs, outputs, call, fp32, stock_out
    result["completed"] = True
    result["correctness_passed"] = all(
        v["status"] == "pass" for v in [*result["validations"], *result["blocks"]]
    )
    result["blocks_complete"] = len(result["blocks"]) == sum(
        len(rows) * args.rounds * 3 for rows in rows_by_point.values()
    )
    save()
    if not result["correctness_passed"] or not result["blocks_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
