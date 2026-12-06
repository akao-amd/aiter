"""BRIEF v1 + Amendment1: counter bounds, stock parity and replay gates."""

import numpy as np
import pytest
import torch

from ow_bench.attention_zero_probability import (
    SENTINEL,
    check_stats,
    make_fixture,
    segment_plan,
    validate_fixture,
)


def test_cpu_segment_geometry():
    lengths = np.array(
        [0, 1, 63, 64, 65, 127, 128, 129, 256, 2049, 32768, 131072], dtype=np.int64
    )
    for split in (2, 4, 8):
        table = np.zeros((len(lengths), 2048), dtype=np.int32)
        active, geometry = segment_plan(lengths, split, table, 1)
        stats = np.full((len(lengths), 2, split, 7), SENTINEL, dtype=np.int32)
        for row, segment in zip(*np.where(active)):
            full, tail, live = geometry[row, segment]
            stats[row, :, segment] = (full, tail, 0, 0, 0, 0, live)
        totals = check_stats(stats, lengths, split, table, 1)
        assert totals["full_pages"] == int((lengths // 64).sum()) * 2
        assert totals["tail_pages"] == int((lengths % 64 != 0).sum()) * 2


@pytest.mark.parametrize(
    "defect",
    (
        "negative-length",
        "long-length",
        "short-table",
        "negative-page",
        "high-page",
        "counter-total",
        "inactive-write",
        "head-pair",
    ),
)
def test_cpu_rejects_defects(defect):
    lengths = np.array([65, 0], dtype=np.int64)
    table = np.zeros((2, 2), dtype=np.int32)
    active, geometry = segment_plan(lengths, 2, table, 1)
    stats = np.full((2, 2, 2, 7), SENTINEL, dtype=np.int32)
    for row, segment in zip(*np.where(active)):
        full, tail, live = geometry[row, segment]
        stats[row, :, segment] = (full, tail, 0, 0, 0, 0, live)
    if defect == "negative-length":
        lengths[0] = -1
    elif defect == "long-length":
        lengths[0] = 1048577
    elif defect == "short-table":
        table = table[:, :1]
    elif defect == "negative-page":
        table[0, 1] = -1
    elif defect == "high-page":
        table[0, 1] = 1
    elif defect == "counter-total":
        stats[0, 0, 0, 6] += 1
    elif defect == "inactive-write":
        stats[1] = 0
    elif defect == "head-pair":
        stats[0, 0, 0, 2] = 1
    with pytest.raises(AssertionError):
        check_stats(stats, lengths, 2, table, 1)


GPU = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="controller GPU required"
)


@GPU
def test_gpu_bounded_zero_page_witness():
    fixture = make_fixture(witness=True)
    report = validate_fixture(fixture, replay=True)
    assert all(report["finite_partials"])
    assert report["counters"]["full_pages"] == 168 * 2 * 4
    assert report["counters"]["zero_pair_pages"] == 168 * 2 * 2


@GPU
@pytest.mark.parametrize("slots", (48, 168))
@pytest.mark.parametrize("strided", (False, True))
def test_gpu_edge_bounds_and_replay(slots, strided):
    report = validate_fixture(
        make_fixture(slots=slots, context=2049, edges=True, strided=strided),
        replay=True,
    )
    assert all(report["finite_partials"])


@GPU
@pytest.mark.parametrize("slots", (48, 168))
def test_gpu_nan_tail_equivalence(slots):
    report = validate_fixture(
        make_fixture(slots=slots, context=2049, nan_tail=True), replay=True
    )
    assert report["partials_bit_exact"]
