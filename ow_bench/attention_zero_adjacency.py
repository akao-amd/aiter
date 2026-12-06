"""BRIEF v1 + Amendment1: full-page adjacency diagnostic, no V omission."""

import importlib
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ow_bench import attention_zero_probability as legacy


FIELDS = legacy.FIELDS + (
    "zero_to_zero",
    "zero_to_nonzero",
    "nonzero_to_zero",
    "nonzero_to_nonzero",
    "first_zero",
    "last_zero",
    "zero_runs",
    "predictor_skipped_v_pages",
)


def page_oracle(eligible, segment, tail_zero=None):
    """Derive counters from an independent ordered full-page Boolean sequence."""
    assert type(segment) is int and segment >= 0
    assert all(type(value) is bool for value in eligible)
    assert tail_zero is None or type(tail_zero) is bool
    full, zero = len(eligible), sum(eligible)
    transitions = [0] * 4
    for before, after in zip(eligible, eligible[1:]):
        transitions[(0 if before else 2) + (0 if after else 1)] += 1
    first = int(bool(eligible) and eligible[0])
    last = int(bool(eligible) and eligible[-1])
    runs = first + transitions[2]
    avoided = transitions[0] + (first if segment == 0 else 0)
    # Controlled GPU fixtures have one nonzero P per row on nonzero pages.
    zero_elements = zero * 1024 + (full - zero) * 1008
    if tail_zero is not None:
        zero_elements += 16 if tail_zero else 0
    return [
        full,
        int(tail_zero is not None),
        zero,
        zero,
        zero,
        zero_elements,
        full * 1024 + (16 if tail_zero is not None else 0),
        *transitions,
        first,
        last,
        runs,
        avoided,
    ]


def check_stats(stats, lengths, split, table, pool_pages):
    """Require complete counters, page geometry, transitions and predictor identities."""
    values = np.asarray(stats)
    assert values.dtype == np.int32 and values.shape == (len(lengths), 2, split, 15)
    totals = legacy.check_stats(values[..., :7], lengths, split, table, pool_pages)
    active, _ = legacy.segment_plan(lengths, split, table, pool_pages)
    for row, pair, segment in np.ndindex(values.shape[:3]):
        count = values[row, pair, segment]
        if not active[row, segment]:
            assert np.all(count == legacy.SENTINEL)
            continue
        full, zero = int(count[0]), int(count[2])
        zz, zn, nz, nn, first, last, runs, avoided = map(int, count[7:])
        assert np.all(count >= 0)
        if full == 0:
            assert np.all(count[7:] == 0)
            continue
        assert first in (0, 1) and last in (0, 1)
        assert zz + zn + nz + nn == full - 1
        assert zero == first + nz + zz
        assert full - zero == 1 - first + zn + nn
        assert runs == first + nz == last + zn
        assert avoided == zz + (first if segment == 0 else 0)
        assert max(0, 2 * zero - full - (segment != 0)) <= avoided
        assert avoided <= (zero if segment == 0 else max(0, zero - 1))
    mask = np.broadcast_to(active[:, None, :], values.shape[:3])
    summed = values[mask].sum(axis=0, dtype=np.int64)
    totals.update(dict(zip(FIELDS[7:], map(int, summed[7:]))))
    return totals


def fixture(
    pattern=None, slots=168, edges=False, strided=False, nan_tail=False, context=2049
):
    result = legacy.make_fixture(
        slots=slots, context=context, edges=edges, strided=strided, nan_tail=nan_tail
    )
    split = result["split"]
    storage = torch.full(
        (slots * 2 * split * 15 + 128,),
        legacy.SENTINEL,
        dtype=torch.int32,
        device=result["call"]["q"].device,
    )
    result["stats_storage"] = storage
    result["stats"] = storage[64:-64].view(slots, 2, split, 15)
    result["expected_stats"] = None
    result["key"] = (
        f"{pattern}_{slots}_{context}_{int(edges)}_{int(strided)}_{int(nan_tail)}"
    )
    if pattern is None:
        return result
    assert pattern in ("alternating", "zero-runs") and slots == 168 and context == 2049
    assert not edges and not nan_tail
    call = result["call"]
    call["q"].zero_()
    call["q"][..., 0] = 8
    call["k"].zero_()
    call["v"].fill_(1)
    call["sinks"].fill_(10)
    # Scores are zero or eight; segment0's max stays at sink10, while
    # segment1 starts with a mandatory score8 witness and retains that max.
    eligible = [
        (
            page % 2 == 0
            if pattern == "alternating"
            else page < 13 or 15 <= page <= 16 or 18 <= page <= 30 or page == 32
        )
        for page in range(33)
    ]
    eligible[17] = False
    for page, zero in enumerate(eligible):
        if not zero:
            call["k"][page, 0, :, 0] = 8
    expected = np.full((slots, 2, split, 15), legacy.SENTINEL, dtype=np.int32)
    expected[:, :, 0] = page_oracle(eligible[:17], 0)
    expected[:, :, 1] = page_oracle(eligible[17:32], 1, eligible[32])
    result["expected_stats"] = expected
    return result


def validate(result, replay=True):
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    call, stats, storage = result["call"], result["stats"], result["stats_storage"]
    active, _ = legacy.segment_plan(
        result["lengths"], result["split"], result["table"], result["pool_pages"]
    )

    def compare(stock, probe, known, state):
        finite = legacy.assert_partials(stock, probe, active)
        assert bool((storage[:64] == legacy.SENTINEL).all())
        assert bool((storage[-64:] == legacy.SENTINEL).all())
        observed = stats.cpu().numpy()
        counts = check_stats(
            observed,
            result["lengths"],
            result["split"],
            result["table"],
            result["pool_pages"],
        )
        if known and result["expected_stats"] is not None:
            assert np.array_equal(observed, result["expected_stats"])
        return dict(
            state=state,
            partials_bit_exact=True,
            finite_partials=finite,
            counters=counts,
            raw_counters=observed.tolist(),
            raw_counters_sha256=hashlib.sha256(observed.tobytes()).hexdigest(),
            known_sequence_checked=known and result["expected_stats"] is not None,
        )

    launched = []
    kernel = ua.kernel_unified_attention_decode_2h

    class AuditedKernel:
        def __getitem__(self, grid):
            assert grid == (2, len(result["lengths"]), result["split"]), grid
            original = kernel[grid]

            def launch(**kwargs):
                fields = kwargs["probability_stats_fields"]
                assert fields == (7 if kwargs["probability_stats_ptr"] is None else 15)
                launched.append(dict(grid=grid, fields=fields))
                return original(**kwargs)

            return launch

    with patch.object(ua, "kernel_unified_attention_decode_2h", AuditedKernel()):
        stock = ua.unified_attention(**call)
        probe = ua.unified_attention(**call, probability_stats=stats)
    assert [row["fields"] for row in launched] == [7, 15]
    records = [compare(stock, probe, True, "eager")]
    if replay:
        for _ in range(3):
            ua.unified_attention(**call)
            ua.unified_attention(**call, probability_stats=stats)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_stock = ua.unified_attention(**call)
            graph_probe = ua.unified_attention(**call, probability_stats=stats)
        for field in ("q", "k", "v"):
            target = call[field].view(torch.uint8)
            saved = target.clone()
            for changed in (True, False):
                target.copy_(saved.bitwise_xor(0x80) if changed else saved)
                stats.fill_(legacy.SENTINEL)
                graph.replay()
                records.append(
                    compare(
                        graph_stock,
                        graph_probe,
                        not changed,
                        f"graph-{field}-{'changed' if changed else 'restored'}",
                    )
                )
                eager_stock = ua.unified_attention(**call)
                fresh = torch.full_like(stats, legacy.SENTINEL)
                eager_probe = ua.unified_attention(**call, probability_stats=fresh)
                legacy.assert_partials(eager_stock, graph_stock, active)
                legacy.assert_partials(eager_probe, graph_probe, active)
                assert torch.equal(
                    fresh, stats
                ), "captured adjacency counters differ from fresh content"
        graph.reset()
    assert all(row["partials_bit_exact"] for row in records)
    record = dict(
        brief="v1 + Amendment1",
        key=result["key"],
        lengths=result["lengths"].tolist(),
        split=result["split"],
        pool_pages=result["pool_pages"],
        launches=launched,
        records=records,
        diagnostic_only=True,
        nomination_allowed=False,
        integration_allowed=False,
        finite_V_certificate_assumed_for_predictor_count=True,
        actual_V_skips_performed=False,
    )
    if "CODEXA_REQ37_OUT" in os.environ:
        root = Path(os.environ["CODEXA_REQ37_OUT"]) / os.environ["CODEXA_REQ37_PHASE"]
        root.mkdir(parents=True, exist_ok=True)
        with (root / (result["key"] + ".json")).open("x") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
    return record


def main():
    """Check both served geometries without a timing or energy measurement."""
    import argparse

    import triton

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    for slots, context in ((168, 32768), (48, 131072)):
        row = validate(fixture(slots=slots, context=context))
        assert all(all(state["finite_partials"]) for state in row["records"])
        rows.append(dict(row, slots=slots, context=context))
    result = dict(
        brief="v1 + Amendment1",
        completed=True,
        diagnostic_only=True,
        nomination_allowed=False,
        integration_allowed=False,
        triton_version=triton.__version__,
        fields=FIELDS,
        rows=rows,
    )
    with Path(args.output).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
