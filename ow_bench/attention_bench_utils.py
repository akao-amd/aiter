"""BRIEF.md v1 + Amendment1: shared attention storage and A/B/A timing helpers."""

import math
import statistics
import time

import torch
import triton

from ow_bench.attention_decode_sweep import make_case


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
