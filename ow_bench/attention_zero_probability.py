"""BRIEF v1 + Amendment1: stock FP8-P counters, diagnostic only."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch


FIELDS = (
    "full_pages",
    "tail_pages",
    "zero_pair_pages",
    "zero_first_head_pages",
    "zero_second_head_pages",
    "zero_elements",
    "live_elements",
)
SENTINEL = -777


def segment_plan(lengths, split, table, pool_pages):
    """Validate all reads before launch and derive active segment geometry."""
    assert split in (2, 4, 8) and isinstance(pool_pages, int) and pool_pages > 0
    lengths, table = np.asarray(lengths), np.asarray(table)
    assert lengths.dtype in (np.int32, np.int64) and lengths.ndim == 1
    assert table.dtype in (np.int32, np.int64) and table.ndim == 2
    assert table.shape[0] == len(lengths)
    assert np.all((lengths >= 0) & (lengths <= 1048576))
    active = np.zeros((len(lengths), split), dtype=bool)
    geometry = np.zeros((len(lengths), split, 3), dtype=np.int32)
    for row, length in enumerate(lengths.tolist()):
        pages = (length + 63) // 64
        assert pages <= table.shape[1]
        ids = table[row, :pages]
        assert np.all((ids >= 0) & (ids < pool_pages))
        span = (length + split * 64 - 1) // (split * 64)
        for segment in range(split):
            start, end = segment * span, min((segment + 1) * span, pages)
            if start >= end:
                continue
            active[row, segment] = True
            full = max(0, min(end, length // 64) - start)
            tokens = min(end * 64, length) - start * 64
            geometry[row, segment] = (full, end - start - full, tokens * 16)
    return active, geometry


def check_stats(stats, lengths, split, table, pool_pages):
    """Check completion, segment bounds and exact denominator totals."""
    active, geometry = segment_plan(lengths, split, table, pool_pages)
    values = np.asarray(stats)
    assert values.dtype == np.int32
    assert values.shape == (len(lengths), 2, split, len(FIELDS))
    for row in range(len(lengths)):
        for pair in range(2):
            for segment in range(split):
                value = values[row, pair, segment]
                if not active[row, segment]:
                    assert np.all(value == SENTINEL)
                    continue
                full, tail, live = geometry[row, segment].tolist()
                assert value[0] == full and value[1] == tail and value[6] == live
                assert np.all(value >= 0)
                assert value[2] <= min(value[3], value[4]) <= full
                assert max(value[3], value[4]) <= full
                assert value[2] >= value[3] + value[4] - full
                assert value[5] <= live and value[5] >= value[2] * 1024
    totals = values[np.broadcast_to(active[:, None, :], values.shape[:3])].sum(
        axis=0, dtype=np.int64
    )
    assert int(totals[6]) == int(np.asarray(lengths, dtype=np.int64).sum()) * 32
    return dict(zip(FIELDS, map(int, totals)))


def make_fixture(
    slots=168, context=256, edges=False, strided=False, witness=False, nan_tail=False
):
    """Use finite declared pages and poison only invalid metadata or tail bytes."""
    assert slots in (48, 168) and context in (256, 2049, 32768, 131072)
    split = 2 if slots == 168 else 8
    maximum = 131136 if slots == 168 else 132160
    pool_pages = (context + 63) // 64 + 2
    columns = (maximum + 63) // 64
    lengths = np.full(slots, context, dtype=np.int64)
    if edges:
        pattern = (0, 1, 7, 63, 64, 65, 127, 128, 129, 257, 1023, 1024, 2048, 2049)
        lengths[:] = 0
        lengths[: len(pattern)] = pattern
    table = np.full((slots, columns), -123456, dtype=np.int32)
    for row, length in enumerate(lengths):
        pages = (int(length) + 63) // 64
        table[row, :pages] = np.arange(pages, dtype=np.int32)
    segment_plan(lengths, split, table, pool_pages)
    device = "cuda"
    fp8 = torch.float8_e4m3fn
    torch.manual_seed(125032)
    query_storage = torch.randn(
        (slots, 2 if strided else 1, 32, 64), dtype=torch.float32, device=device
    ).to(fp8)
    query = query_storage[:, 0]
    key = torch.randn((pool_pages, 64, 4, 64), dtype=torch.float32, device=device).to(
        fp8
    )
    value = torch.randn_like(key, dtype=torch.float32).to(fp8)
    if witness:
        assert context == 256 and slots == 168 and not edges
        query.zero_()
        query[..., 0] = 8
        key.zero_()
        key[0, 0, :, 0] = 8
        key[2, 0, :, 0] = 8
        value.fill_(1)
    if nan_tail:
        assert context == 2049 and not edges
        key[32, 1:] = float("nan")
        value[32, 1:] = float("nan")
    stats_storage = torch.full(
        (slots * 2 * split * 7 + 128,), SENTINEL, dtype=torch.int32, device=device
    )
    stats = stats_storage[64:-64].view(slots, 2, split, 7)
    out = torch.empty((slots, 32, 64), dtype=torch.bfloat16, device=device)
    call = dict(
        q=query,
        k=key,
        v=value,
        out=out,
        cu_seqlens_q=torch.arange(slots + 1, dtype=torch.int32, device=device),
        max_seqlen_q=1,
        seqused_k=torch.tensor(lengths, dtype=torch.int64, device=device),
        max_seqlen_k=maximum,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        block_table=torch.tensor(table, dtype=torch.int32, device=device),
        softcap=0.0,
        q_descale=torch.tensor([1.0], dtype=torch.float32, device=device),
        k_descale=torch.tensor([1.0], dtype=torch.float32, device=device),
        v_descale=torch.tensor([0.75], dtype=torch.float32, device=device),
        sinks=(
            None if witness else torch.zeros((32,), dtype=torch.bfloat16, device=device)
        ),
        skip_reduce=True,
        backend="gluon",
    )
    return dict(
        call=call,
        lengths=lengths,
        table=table,
        pool_pages=pool_pages,
        split=split,
        stats=stats,
        stats_storage=stats_storage,
        query_storage=query_storage,
    )


def assert_partials(stock, probe, active):
    assert (
        isinstance(stock, tuple)
        and isinstance(probe, tuple)
        and len(stock) == len(probe) == 3
    )
    finite = []
    for left, right in zip(stock, probe):
        assert left.dtype == right.dtype == torch.float32 and left.shape == right.shape
        mask = torch.tensor(active, dtype=torch.bool, device=left.device)[:, None, :]
        if left.ndim == 4:
            mask = mask[..., None]
        mask = mask.expand_as(left)
        one, two = left[mask].contiguous(), right[mask].contiguous()
        assert torch.equal(
            one.view(torch.uint8), two.view(torch.uint8)
        ), "instrumented partial is not bit-exact with stock"
        finite.append(bool(torch.isfinite(one).all().item()))
    return finite


def validate_fixture(fixture, replay=False):
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    call = fixture["call"]
    active, _ = segment_plan(
        fixture["lengths"], fixture["split"], fixture["table"], fixture["pool_pages"]
    )

    def compare(stock, probe):
        finite = assert_partials(stock, probe, active)
        storage = fixture["stats_storage"]
        assert bool((storage[:64] == SENTINEL).all()) and bool(
            (storage[-64:] == SENTINEL).all()
        )
        counters = check_stats(
            fixture["stats"].cpu().numpy(),
            fixture["lengths"],
            fixture["split"],
            fixture["table"],
            fixture["pool_pages"],
        )
        return dict(partials_bit_exact=True, finite_partials=finite, counters=counters)

    stock = ua.unified_attention(**call)
    probe = ua.unified_attention(**call, probability_stats=fixture["stats"])
    report = compare(stock, probe)
    if replay:
        retained = []
        for _ in range(3):
            retained.append(ua.unified_attention(**call))
            retained.append(
                ua.unified_attention(**call, probability_stats=fixture["stats"])
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_stock = ua.unified_attention(**call)
            graph_probe = ua.unified_attention(
                **call, probability_stats=fixture["stats"]
            )
        states = []
        for field in ("q", "k", "v"):
            target = call[field].view(torch.uint8)
            saved = target.clone()
            for changed in (True, False):
                target.copy_(saved.bitwise_xor(0x80) if changed else saved)
                graph.replay()
                states.append(compare(graph_stock, graph_probe))
                eager_stock = ua.unified_attention(**call)
                assert_partials(eager_stock, graph_stock, active)
        report["replay_states"] = states
    return report


def main():
    import triton

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    results = []
    for slots, context in ((168, 32768), (48, 131072)):
        fixture = make_fixture(slots=slots, context=context)
        result = validate_fixture(fixture, replay=True)
        assert all(result["finite_partials"])
        results.append(
            dict(slots=slots, context=context, split=fixture["split"], **result)
        )
    Path(args.output).write_text(
        json.dumps(
            dict(
                brief="v1",
                amendment=1,
                completed=True,
                diagnostic_only=True,
                nomination_allowed=False,
                triton_version=triton.__version__,
                torch_version=torch.__version__,
                rows=results,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
