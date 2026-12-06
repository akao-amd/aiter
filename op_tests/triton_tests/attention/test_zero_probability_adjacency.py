"""BRIEF v1 + Amendment1: ordered zero-page counters, exact stock/replay gates."""

from itertools import product

import numpy as np
import pytest
import torch

from ow_bench.attention_zero_adjacency import (
    check_stats,
    fixture,
    page_oracle,
    validate,
)


def test_cpu_all_ordered_patterns():
    for full in range(1, 11):
        for pattern in product((False, True), repeat=full):
            for segment in (0, 1):
                values = np.array(page_oracle(pattern, segment), dtype=np.int32)
                lengths = np.array([full * 128], dtype=np.int64)
                table = np.zeros((1, full * 2), dtype=np.int32)
                stats = np.empty((1, 2, 2, 15), dtype=np.int32)
                stats[:, :, 0] = page_oracle(pattern, 0)
                stats[:, :, 1] = page_oracle(pattern, 1)
                check_stats(stats, lengths, 2, table, 1)
                assert values[14] == sum(
                    a and b for a, b in zip(pattern, pattern[1:])
                ) + (int(pattern[0]) if segment == 0 else 0)


@pytest.mark.parametrize("field", tuple(range(7, 15)))
def test_cpu_rejects_bad_adjacency(field):
    stats = np.empty((1, 2, 2, 15), dtype=np.int32)
    stats[:, :, 0] = page_oracle((True, False, True, True), 0)
    stats[:, :, 1] = page_oracle((False, True, False, False), 1)
    stats[0, 0, 0, field] += 1
    with pytest.raises(AssertionError):
        check_stats(
            stats,
            np.array([512], dtype=np.int64),
            2,
            np.zeros((1, 8), dtype=np.int32),
            1,
        )


GPU = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="controller native GPU required"
)


@GPU
@pytest.mark.parametrize("pattern", ("alternating", "zero-runs"))
@pytest.mark.parametrize("strided", (False, True))
def test_gpu_ordered_pattern_replay(pattern, strided):
    result = validate(fixture(pattern=pattern, strided=strided))
    assert all(
        row["partials_bit_exact"] and all(row["finite_partials"])
        for row in result["records"]
    )
    assert result["records"][0]["known_sequence_checked"]


@GPU
@pytest.mark.parametrize("slots", (48, 168))
@pytest.mark.parametrize("strided", (False, True))
def test_gpu_empty_tail_and_strided_replay(slots, strided):
    result = validate(fixture(slots=slots, edges=True, strided=strided))
    assert all(
        row["partials_bit_exact"] and all(row["finite_partials"])
        for row in result["records"]
    )


@GPU
@pytest.mark.parametrize("slots", (48, 168))
def test_gpu_nan_tail_parity(slots):
    result = validate(fixture(slots=slots, nan_tail=True))
    assert all(row["partials_bit_exact"] for row in result["records"])
