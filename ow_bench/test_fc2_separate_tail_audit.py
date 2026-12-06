# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Reject extra/missing launches, pointer divergence and wrong column owners."""

from copy import copy

import pytest
import torch

from ow_bench.fc2_separate_tail_reference import LaunchAudit
from ow_bench.fc2_streamed_pair_x_dispatch import actual_wrapper


def rows(mode):
    call, _, _, _ = actual_wrapper(allow_launch_sequence=True)
    result = call(fc1=True)
    result.extend(call(fc1=False, flags={"_FC2_SEPARATE_N_TAIL": mode}))
    return result


class Kernel:
    def __init__(self, names):
        self.arg_names = names
        self.calls = []

    def __getitem__(self, grid):
        def capture(*pos, **kw):
            self.calls.append((grid, pos, kw))

        return capture


def run(sequence, mode):
    kernel = Kernel(list(sequence[0]))
    audit = LaunchAudit(kernel, 3, separate_tail=mode)
    for row in sequence:
        audit[(row["grid_m"] * row["grid_n"],)](**row)
    result = audit.summary()
    assert len(kernel.calls) == len(sequence)
    return result


@pytest.mark.parametrize("mode", (False, True))
def test_launch_ledger(mode):
    result = run(rows(mode), mode)
    assert result["logical_moe_calls"] == result["fc1_launches"] == 1
    assert result["fc2_launches"] == 1 + int(mode)
    assert result["fc2_tail_launches"] == result["fc2_full_launches"] == int(mode)
    assert result["fc2_stock_launches"] == int(not mode)
    assert [r["column_lo"] for r in result["records"][1:]] == (
        [0, 2816] if mode else [0]
    )
    assert result["records"][-1]["column_hi"] == 2880


@pytest.mark.parametrize(
    "field,value",
    (
        ("FC2_N_TILE_OFFSET", 43),
        ("FC2_N_TILE_OFFSET", True),
        ("BLOCK_N", 128),
        ("grid_n", 2),
        ("grid_m", 163),
        ("WEIGHT_K_LIMIT", 0),
        ("ROW_TILE_FACTOR", 2),
        ("N", 2816),
        ("K", 1440),
        ("SPARSE_ROW_WMMA", True),
        ("NUM_BUFFERS", 1),
        ("num_warps", 8),
        ("stride_y_m", 2816),
    ),
)
def test_bad_tail(field, value):
    sequence = rows(True)
    sequence[-1][field] = value
    with pytest.raises(AssertionError):
        run(sequence, True)


@pytest.mark.parametrize(
    "name",
    ("Y", "X", "W", "WMxScale", "B", "ExptHist", "ExptOffs", "ExptOffsSum", "ExptData"),
)
def test_full_tail_pointer_divergence(name):
    sequence = rows(True)
    sequence[-1][name] = torch.empty_like(sequence[-1][name], device="meta")
    with pytest.raises(AssertionError):
        run(sequence, True)


@pytest.mark.parametrize(
    "indices", ((0, 1), (0, 2, 1), (0, 1, 2, 2), (1, 2), (0, 0, 1, 2))
)
def test_missing_extra_or_reordered(indices):
    sequence = rows(True)
    sequence = [copy(sequence[i]) for i in indices]
    with pytest.raises(AssertionError):
        run(sequence, True)
