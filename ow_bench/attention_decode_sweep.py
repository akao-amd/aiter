"""BRIEF.md v1 + Amendment1: decode sweep with reference and graph checks.

Only this benchmark process overrides launch configs. Repository tables and
server dispatch keep their committed values. The controller supplies the GPU.
"""

import argparse
import importlib
import json
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import triton


def load_attention_reference():
    """BRIEF.md v1: prepare legacy test imports in Triton-only processes."""
    import aiter

    if aiter.AITER_TRITON_ONLY:
        # core adds jit/utils for shuffle's legacy bare build_targets import.
        from aiter.jit import core as _jit_core  # noqa: F401
        from aiter.utility import dtypes

        # The shared MHA test helpers use the alias skipped by Triton-only init.
        aiter.dtypes = dtypes
    return importlib.import_module(
        "op_tests.triton_tests.attention.test_unified_attention"
    )


def candidates(preset):
    rows = [{"name": "baseline", "producer": "default"}]
    if preset == "reduce":
        for heads in (4, 8, 16):
            for warps in (1, 2, 4):
                rows.append(
                    {
                        "name": f"reduce-h{heads}-nw{warps}",
                        "producer": "default",
                        "tiled": True,
                        "reduce_heads": heads,
                        "reduce_warps": warps,
                    }
                )
    elif preset == "coarse":
        for segments in (2, 4, 8, 16):
            rows.append(
                {"name": f"2h-s{segments}", "producer": "2h", "segments": segments}
            )
        for stages in (1, 2, 4):
            rows.append({"name": f"2h-st{stages}", "producer": "2h", "stages": stages})
        for waves in (1, 4):
            rows.append({"name": f"2h-we{waves}", "producer": "2h", "waves": waves})
        for warps in (2, 4):
            rows.append({"name": f"2h-nw{warps}", "producer": "2h", "warps": warps})
        for segments in (1, 2, 4, 8):
            rows.append(
                {"name": f"3d-s{segments}", "producer": "3d", "segments": segments}
            )
    else:
        for segments in (2, 4, 8, 16):
            for warps in (1, 2):
                for stages in (2, 3, 4):
                    for waves in (1, 2):
                        rows.append(
                            {
                                "name": f"2h-s{segments}-nw{warps}-st{stages}-we{waves}",
                                "producer": "2h",
                                "segments": segments,
                                "warps": warps,
                                "stages": stages,
                                "waves": waves,
                            }
                        )
    rows.append({"name": "baseline-after", "producer": "default"})
    return rows


@contextmanager
def steer(ua, row, observed):
    loader = ua.get_unified_attention_config

    def config(op, params, backend="triton", **kwargs):
        selected = loader(op, params, backend=backend, **kwargs)
        if op == "kv_split" and "segments" in row:
            selected["NUM_SEGMENTS"] = row["segments"]
            selected["TILE_SIZE"] = 64
        if op == "attn_decode_2h":
            for source, target in (
                ("warps", "num_warps"),
                ("stages", "num_stages"),
                ("waves", "waves_per_eu"),
            ):
                if source in row:
                    selected[target] = row[source]
        if op == "reduce" and backend == "gluon" and row.get("tiled"):
            selected["TILED_HEADS"] = row["reduce_heads"]
            selected["TILED_NUM_WARPS"] = row["reduce_warps"]
        observed[f"{backend}:{op}"] = selected.copy()
        return selected

    producers = tuple(
        (section, enabled and row["producer"] != "3d", supported, launch)
        for section, enabled, supported, launch in ua._TRITON_SPLIT_DECODE_PRODUCERS
    )
    with patch.object(ua, "get_unified_attention_config", config), patch.object(
        ua, "_TRITON_SPLIT_DECODE_PRODUCERS", producers
    ), patch.object(
        ua, "_UA_STATIC_KV_STRIDES", row.get("static_strides", False), create=True
    ), patch.object(
        ua, "_UA_TILED_REDUCE", row.get("tiled", False), create=True
    ), patch.object(
        ua, "_UA_PRIMARY_DECODE_SPLIT", row.get("primary_split", False), create=True
    ):
        yield


def make_case(
    batch,
    context,
    fp8,
    *,
    edges=False,
    use_sinks=True,
    seed=1205,
    padded_slots=0,
    seq_lens_dtype=torch.int32,
):
    device = torch.device("cuda", 0)
    torch.manual_seed(seed)
    page, heads, kv_heads, head_dim = 64, 32, 4, 64
    pages = triton.cdiv(context, page)
    total_pages = batch * pages
    shape = (total_pages, page, kv_heads, head_dim)
    k = torch.empty(shape, device=device, dtype=fp8)
    v = torch.empty_like(k)
    for begin in range(0, total_pages, 2048):
        end = min(total_pages, begin + 2048)
        k[begin:end] = (
            torch.randn(k[begin:end].shape, dtype=torch.float32, device=device) * 16
        ).to(fp8)
        v[begin:end] = (
            torch.randn(v[begin:end].shape, dtype=torch.float32, device=device) * 16
        ).to(fp8)
    q_storage = torch.empty(
        (batch, 2 if edges else 1, heads, head_dim), dtype=fp8, device=device
    )
    q = q_storage[:, 0]
    q.copy_((torch.randn(q.shape, dtype=torch.float32, device=device) * 16).to(fp8))
    lengths = [context] * batch
    if edges:
        lengths = [context, 65, 64, 1, 129, 128, 7, min(context, 1024)][:batch]
    slots = batch + (max(2, padded_slots) if edges else padded_slots)
    block_table = torch.arange(slots * pages, device=device, dtype=torch.int32).reshape(
        slots, pages
    )
    if slots > batch:
        block_table[batch:].zero_()
    # Permute each sequence's pages, leaving all addresses within its allocation.
    permutation = torch.randperm(pages, device=device)
    block_table[:batch] = block_table[:batch, permutation]
    seq_lens = torch.tensor(
        lengths + [0] * (slots - batch), dtype=seq_lens_dtype, device=device
    )
    cu_q = torch.tensor(
        list(range(batch + 1)) + [batch] * (slots - batch),
        dtype=torch.int32,
        device=device,
    )
    scale = torch.tensor([1 / 16], dtype=torch.float32, device=device)
    out = torch.empty((batch, heads, head_dim), dtype=torch.bfloat16, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device) if use_sinks else None
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        seqused_k=seq_lens,
        max_seqlen_k=context,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0,
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
        sinks=sink,
        backend="gluon",
        equal_seqlen_q=True,
    )
    return kwargs, lengths


def reference(kwargs, lengths, ref_paged_attn):
    """Use the existing reference one sequence at a time to limit FP32 scratch."""
    results = []
    for seq, length in enumerate(lengths):
        pages = triton.cdiv(length, 64)
        ids = kwargs["block_table"][seq, :pages].to(torch.int64)
        key = kwargs["k"].view(torch.uint8)[ids].view(kwargs["k"].dtype)
        value = kwargs["v"].view(torch.uint8)[ids].view(kwargs["v"].dtype)
        local_table = torch.arange(pages, dtype=torch.int32, device=key.device).reshape(
            1, pages
        )
        results.append(
            ref_paged_attn(
                query=kwargs["q"][seq : seq + 1],
                key_cache=key,
                value_cache=value,
                query_lens=[1],
                kv_lens=[length],
                block_tables=local_table,
                scale=kwargs["softmax_scale"],
                out_dtype=torch.bfloat16,
                sinks=kwargs["sinks"],
                q_descale=kwargs["q_descale"],
                k_descale=kwargs["k_descale"],
                v_descale=kwargs["v_descale"],
            )
        )
    return torch.cat(results)


def check(actual, expected, *, atol=1.5e-2, rtol=1e-2, max_relative_rms=None):
    actual_f, expected_f = actual.float(), expected.float()
    difference = (actual_f - expected_f).abs()
    stats = {
        "status": "pass",
        "atol": atol,
        "rtol": rtol,
        "max_abs": difference.max().item(),
        "rms": difference.square().mean().sqrt().item(),
        "exact_fraction": (actual == expected).float().mean().item(),
        "relative_rms": (
            difference.square().mean().sqrt()
            / expected_f.square().mean().sqrt().clamp_min(1e-12)
        ).item(),
    }
    torch.testing.assert_close(actual_f, expected_f, atol=atol, rtol=rtol)
    if max_relative_rms is not None:
        stats["max_relative_rms"] = max_relative_rms
        if not stats["relative_rms"] <= max_relative_rms:
            stats["status"] = "fail"
        assert stats["relative_rms"] <= max_relative_rms, stats
    return stats


def capture(call, warmup):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            buffers = call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        buffers = call()
    return graph, buffers


def time_graph(graph, repeats, inner):
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    for begin, end in pairs:
        begin.record()
        for _ in range(inner):
            graph.replay()
        end.record()
    torch.cuda.synchronize()
    samples = [begin.elapsed_time(end) * 1000 / inner for begin, end in pairs]
    return {"median_us": statistics.median(samples), "samples_us": samples}


def reference_fp8_p(kwargs, lengths, segments, tile=64):
    """BRIEF.md v1: model online softmax with unnormalized FP8 P before PV."""
    outputs = []
    dtype, heads = kwargs["q"].dtype, kwargs["q"].shape[1]
    qk_scale = kwargs["softmax_scale"] * 1.4426950408889634
    for name in ("q_descale", "k_descale"):
        if kwargs[name] is not None:
            qk_scale = qk_scale * kwargs[name]
    v_scale = kwargs["v_descale"] if kwargs["v_descale"] is not None else 1.0
    for seq, length in enumerate(lengths):
        ids = kwargs["block_table"][
            seq, : triton.cdiv(length, kwargs["k"].shape[1])
        ].long()
        caches = []
        for name in ("k", "v"):
            values = kwargs[name].view(torch.uint8)[ids].view(dtype).float()
            values = values.reshape(-1, values.shape[-2], values.shape[-1])[:length]
            caches.append(values.repeat_interleave(heads // values.shape[1], dim=1))
        key, value = caches
        scores = torch.einsum("hd,khd->hk", kwargs["q"][seq].float(), key) * qk_scale
        tiles_per_segment = triton.cdiv(length, segments * tile)
        partials = []
        for segment in range(segments):
            start = segment * tiles_per_segment * tile
            end = min(start + tiles_per_segment * tile, length)
            if start >= end:
                continue
            maximum = (
                kwargs["sinks"] * 1.4426950408889634
                if segment == 0 and kwargs["sinks"] is not None
                else torch.full(
                    (heads,), -float("inf"), dtype=torch.float32, device=scores.device
                )
            )
            denominator = torch.ones_like(maximum)
            accumulator = torch.zeros_like(kwargs["out"][seq], dtype=torch.float32)
            for begin in range(start, end, tile):
                stop = min(begin + tile, end)
                score = scores[:, begin:stop]
                next_maximum = torch.maximum(maximum, score.max(dim=1).values)
                probability = torch.exp2(score - next_maximum[:, None])
                alpha = torch.exp2(maximum - next_maximum)
                denominator = denominator * alpha + probability.sum(dim=1)
                accumulator = accumulator * alpha[:, None] + torch.einsum(
                    "hk,khd->hd", probability.to(dtype).float(), value[begin:stop]
                )
                maximum = next_maximum
            partials.append((maximum, denominator, accumulator * v_scale))
        maxima = torch.stack([part[0] for part in partials])
        factors = torch.exp2(maxima - maxima.max(dim=0).values)
        denominator = (torch.stack([part[1] for part in partials]) * factors).sum(dim=0)
        numerator = (
            torch.stack([part[2] for part in partials]) * factors[:, :, None]
        ).sum(dim=0)
        outputs.append((numerator / denominator[:, None]).to(kwargs["out"].dtype))
    return torch.stack(outputs)


def comparison(actual, expected, *, atol=1.5e-2, rtol=1e-2):
    """Return explicit gate results and per-sequence mismatch diagnostics."""
    difference = (actual.float() - expected.float()).abs()
    failed = (
        ~torch.isfinite(actual.float())
        | ~torch.isfinite(expected.float())
        | (difference > atol + rtol * expected.float().abs())
    )
    record = {
        "atol": atol,
        "rtol": rtol,
        "max_abs": difference.max().item(),
        "rms": difference.square().mean().sqrt().item(),
        "mismatched": int(failed.sum()),
        "elements": failed.numel(),
        "per_sequence_mismatched": failed.reshape(failed.shape[0], -1)
        .sum(dim=1)
        .tolist(),
        "per_sequence_max_abs": difference.reshape(difference.shape[0], -1)
        .max(dim=1)
        .values.tolist(),
    }
    record["status"] = "pass" if record["mismatched"] == 0 else "fail"
    return record


def validate_edge_pages(kwargs, lengths):
    """Reject unprovisioned live pages before correctness launches or replay."""
    table = kwargs["block_table"]
    published = kwargs["seqused_k"].tolist()
    assert published == list(lengths) + [0] * (len(published) - len(lengths)), (
        "edge length metadata mismatch",
        published,
        lengths,
    )
    assert len(lengths) == kwargs["q"].shape[0] == kwargs["out"].shape[0]
    for sequence, length in enumerate(lengths):
        page_count = triton.cdiv(length, kwargs["k"].shape[1])
        assert 0 < page_count <= table.shape[1], (sequence, length, table.shape)
        ids = table[sequence, :page_count].tolist()
        for cache in ("k", "v"):
            assert all(0 <= page < kwargs[cache].shape[0] for page in ids), (
                "unprovisioned live KV page",
                sequence,
                length,
                cache,
                ids,
            )


def edge_phase(
    ua, row, kwargs, lengths, ref_paged_attn, phase, launch, replay_configs=None
):
    print(
        json.dumps(
            {
                "brief": "v1",
                "kind": "edge_start",
                "name": row["name"],
                "producer": row["producer"],
                "phase": phase,
                "lengths": list(lengths),
            }
        ),
        flush=True,
    )
    validate_edge_pages(kwargs, lengths)
    stock = torch.empty_like(kwargs["out"])
    stock_configs, candidate_configs = {}, {}
    with steer(ua, {"name": "stock", "producer": "default"}, stock_configs):
        ua.unified_attention(**dict(kwargs, out=stock))
    split = stock_configs.get(
        "triton:kv_split", stock_configs.get("gluon:kv_split", {})
    )
    actual = stock_configs.get("harness:producer_launch", {}).get("unique_launches", [])
    if actual:
        assert len(actual) == 1, stock_configs
        split = dict(
            NUM_SEGMENTS=actual[0]["NUM_SEGMENTS_PER_SEQ"],
            TILE_SIZE=actual[0]["TILE_SIZE"],
        )
    matched = reference_fp8_p(
        kwargs, lengths, split.get("NUM_SEGMENTS", 1), split.get("TILE_SIZE", 64)
    )
    fp32 = reference(kwargs, lengths, ref_paged_attn)
    with steer(ua, row, candidate_configs):
        launch()
    gates = {
        "stock_vs_fp8_p": comparison(stock, matched),
        "stock_vs_fp32": comparison(stock, fp32, atol=0.15, rtol=0.15),
        "candidate_vs_stock": comparison(
            kwargs["out"],
            stock,
            atol=row.get(
                "stock_atol",
                1e-4 if row.get("tiled") and "segments" not in row else 1.5e-2,
            ),
            rtol=row.get("stock_rtol", 1e-2),
        ),
        "candidate_vs_fp32": comparison(kwargs["out"], fp32, atol=0.15, rtol=0.15),
        "strict_fp32_diagnostic": comparison(stock, fp32),
    }
    if row.get("candidate_fp8_p"):
        audit = (replay_configs or candidate_configs)["harness:producer_launch"]
        assert len(audit["unique_launches"]) == 1, audit
        candidate_launch = audit["unique_launches"][0]
        candidate_matched = reference_fp8_p(
            kwargs,
            lengths,
            candidate_launch["NUM_SEGMENTS_PER_SEQ"]
            * candidate_launch.get("INTERNAL_SEGMENTS", 1),
            candidate_launch["TILE_SIZE"],
        )
        gates["candidate_vs_fp8_p"] = comparison(kwargs["out"], candidate_matched)
    passed = all(
        gates[name]["status"] == "pass"
        for name in (
            "stock_vs_fp8_p",
            "stock_vs_fp32",
            "candidate_vs_stock",
            "candidate_vs_fp32",
        )
    )
    passed = (
        passed
        and gates.get("candidate_vs_fp8_p", {"status": "pass"})["status"] == "pass"
    )
    record = {
        "brief": "v1",
        "kind": "edge_check",
        "name": row["name"],
        "phase": phase,
        "lengths": list(lengths),
        "q_stride": list(kwargs["q"].stride()),
        "padded_slots": len(kwargs["seqused_k"]) - len(lengths),
        "sinks": kwargs["sinks"] is not None,
        "stock_launch_configs": stock_configs,
        "candidate_launch_configs": replay_configs or candidate_configs,
        "status": "pass" if passed else "fail",
        "gates": gates,
    }
    print(json.dumps(record), flush=True)
    return record


def graph_correctness(
    ua,
    row,
    fp8,
    ref_paged_attn,
    *,
    use_sinks=True,
    padded_slots=2,
    seq_lens_dtype=torch.int32,
    prepare_replay=None,
):
    kwargs, lengths = make_case(
        8,
        2049,
        fp8,
        edges=True,
        use_sinks=use_sinks,
        padded_slots=padded_slots,
        seq_lens_dtype=seq_lens_dtype,
    )
    phases = [
        edge_phase(
            ua,
            row,
            kwargs,
            lengths,
            ref_paged_attn,
            "eager_combined",
            lambda: ua.unified_attention(**kwargs),
        )
    ]
    replay_configs = {}
    with steer(ua, row, replay_configs):
        graph, buffers = capture(lambda: ua.unified_attention(**kwargs), 3)
    for length1, length2 in ((64, 65), (65, 64)):
        lengths[1], lengths[2] = length1, length2
        if prepare_replay is not None:
            prepare_replay(kwargs, lengths)
        kwargs["seqused_k"][1] = length1
        kwargs["seqused_k"][2] = length2
        kwargs["q"].view(torch.uint8).bitwise_xor_(0x80)
        kwargs["out"].fill_(float("nan"))
        phases.append(
            edge_phase(
                ua,
                row,
                kwargs,
                lengths,
                ref_paged_attn,
                f"replay_tails_{length1}_{length2}_q_sign_flip",
                graph.replay,
                replay_configs,
            )
        )
    del graph, buffers
    return {
        "status": "pass" if all(p["status"] == "pass" for p in phases) else "fail",
        "padded_slots": len(kwargs["seqused_k"]) - len(lengths),
        "page_tail_replay": True,
        "strided_query": True,
        "seq_lens_dtype": str(kwargs["seqused_k"].dtype),
        "nonunit_scales": True,
        "sinks": use_sinks,
        "phases": phases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--points",
        nargs="+",
        choices=["tp2-32k", "tp2-128k"],
        default=["tp2-32k", "tp2-128k"],
    )
    parser.add_argument(
        "--preset", choices=["coarse", "fine", "reduce"], default="coarse"
    )
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--inner", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    rows = candidates(args.preset)
    if args.only:
        rows = [row for row in rows if row["name"] in args.only]
    if args.list:
        print(json.dumps({"brief": "v1", "candidates": rows}, indent=2))
        return
    if args.json is None:
        parser.error("--json is required for GPU measurements")
    if min(args.repeats, args.inner, args.warmup) < 1:
        parser.error("timing counts must be positive")
    if not rows:
        parser.error("no matching candidates")
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a controller-scheduled GPU stack")
    torch.cuda.set_device(0)
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    from aiter.ops.triton.utils.types import e4m3_dtype

    ref_paged_attn = load_attention_reference().ref_paged_attn
    if ua.DEVICE_ARCH != "gfx1250":
        raise RuntimeError(f"gfx1250 is required, found {ua.DEVICE_ARCH}")
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {
        "brief": "v1",
        "triton": triton.__version__,
        "torch": torch.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(torch.cuda.get_device_properties(0)),
        "rows": [],
        "expected_points": args.points,
        "expected_rows": [row["name"] for row in rows],
        "completed": False,
        "correctness_passed": False,
    }

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    shapes = {"tp2-32k": (168, 32768), "tp2-128k": (44, 131072)}
    with torch.no_grad():
        for point in args.points:
            batch, context = shapes[point]
            kwargs, lengths = make_case(batch, context, e4m3_dtype)
            ref = reference(kwargs, lengths, ref_paged_attn)
            with steer(ua, {"name": "stock", "producer": "default"}, {}):
                ua.unified_attention(**kwargs)
            check(kwargs["out"], ref)
            baseline_out = kwargs["out"].clone()
            for row in rows:
                measured = None
                try:
                    observed = {}
                    with steer(ua, row, observed):
                        ua.unified_attention(**kwargs)
                        correctness = check(kwargs["out"], ref)
                        baseline_diff = check(kwargs["out"], baseline_out)
                        graph, buffers = capture(
                            lambda call_kwargs=kwargs: ua.unified_attention(
                                **call_kwargs
                            ),
                            args.warmup,
                        )
                        full = time_graph(graph, args.repeats, args.inner)
                        graph.replay()
                        check(kwargs["out"], ref)
                        del graph, buffers
                        if (
                            observed.get("triton:kv_split", {}).get("NUM_SEGMENTS", 1)
                            > 1
                        ):
                            producer_graph, buffers = capture(
                                lambda call_kwargs=kwargs: ua.unified_attention(
                                    **call_kwargs, skip_reduce=True
                                ),
                                args.warmup,
                            )
                            producer = time_graph(
                                producer_graph, args.repeats, args.inner
                            )
                            del producer_graph, buffers
                        else:
                            producer = full.copy()
                    measured = {
                        "point": point,
                        "batch": batch,
                        "context": context,
                        **row,
                        "launch_configs": observed,
                        "correctness_ref": correctness,
                        "difference_baseline": baseline_diff,
                        "graph_correctness": None,
                        "full": full,
                        "producer_only": producer,
                        "read_bytes": sum(lengths) * 4 * 64 * 2,
                        "tb_s": sum(lengths) * 4 * 64 * 2 / producer["median_us"] / 1e6,
                    }
                    result["rows"].append(measured)
                    save()
                    try:
                        measured["graph_correctness"] = graph_correctness(
                            ua, row, e4m3_dtype, ref_paged_attn
                        )
                        measured["status"] = measured["graph_correctness"]["status"]
                    except AssertionError as error:
                        measured["status"] = "fail"
                        measured["graph_correctness"] = {
                            "status": "fail",
                            "error": str(error),
                        }
                    print(json.dumps(measured), flush=True)
                    save()
                except Exception as error:
                    failure = {
                        "point": point,
                        "batch": batch,
                        "context": context,
                        **row,
                        "status": "fail",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "launch_configs": observed,
                    }
                    if measured is None:
                        result["rows"].append(failure)
                    else:
                        measured.update(failure)
                    print(json.dumps(failure), flush=True)
                    save()
                    if "illegal memory access" in str(error).lower():
                        raise
            del kwargs, ref, baseline_out
    result["completed"] = True
    result["correctness_passed"] = all(
        row.get("status") == "pass" for row in result["rows"]
    )
    save()
    if not result["correctness_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
