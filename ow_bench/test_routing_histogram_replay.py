# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Exact CPU degree witnesses for all 720 observed histograms."""

import pytest

from ow_bench.routing_histogram_replay import assign_top4, dataset


OBSERVATIONS, SHA256 = dataset()


@pytest.mark.parametrize(
    "observation", OBSERVATIONS, ids=lambda r: f"s{r['sample']}_l{r['layer']}"
)
def test_observed_counts(observation):
    ids = assign_top4(observation["counts"])
    assert ids == assign_top4(observation["counts"])
    assert len(ids) == 168 and all(len(row) == len(set(row)) == 4 for row in ids)
    actual = [0] * 128
    for row in ids:
        for expert in row:
            actual[expert] += 1
    assert actual == observation["counts"]


@pytest.mark.parametrize(
    "bad",
    (
        [0] * 128,
        [169] * 4 + [0] * 124,
        [168] * 4 + [0] * 123,
        [168.0] * 4 + [0] * 124,
        [True] * 128,
    ),
)
def test_invalid_counts(bad):
    with pytest.raises(AssertionError):
        assign_top4(bad)
