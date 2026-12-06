# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Reject absent/mistyped stream witnesses and missing retained FC1 state."""

import pytest
import torch

from ow_bench.fc2_streamed_pair_x_common import LaunchAudit
from ow_bench.fc2_streamed_pair_x_dispatch import actual_wrapper


class Kernel:
    arg_names = ()

    def __getitem__(self, grid):
        return lambda *pos, **kw: None


@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("gamma_dtype", (torch.float32, torch.bfloat16, None))
def test_actual_witnesses(enabled, gamma_dtype):
    call, _, _, _ = actual_wrapper()
    audit = LaunchAudit(Kernel(), 3, streamed_pair=enabled)
    rows = (
        call(streamed_pair=enabled),
        call(
            fc1=False,
            streamed_pair=enabled,
            options={
                "gammas": (
                    None
                    if gamma_dtype is None
                    else torch.empty(672, dtype=gamma_dtype, device="meta")
                )
            },
        ),
    )
    for row in rows:
        audit[(row["grid_m"] * row["grid_n"],)](**row)
    result = audit.summary()
    assert result["selected_fc2_streamed_pair_x"] is enabled
    assert result["streamed_fc2_launches"] == int(enabled)
    assert result["weight_n_2880_launches"] == result["row8_fc1_launches"] == 1
    assert [r["gamma_dtype"] for r in result["records"]] == [
        None,
        None if gamma_dtype is None else str(gamma_dtype),
    ]


@pytest.mark.parametrize(
    "key,bad,fc1",
    (
        ("FC2_STREAMED_PAIR_X", False, False),
        ("FC2_STREAMED_PAIR_X", 1, False),
        ("FC2_STREAMED_PAIR_X", True, True),
        ("BLOCK_M", 16, False),
        ("ROW_TILE_FACTOR", 1, False),
        ("WEIGHT_N_LIMIT", 0, True),
        ("FC1_EPILOGUE_ROW8", False, True),
        ("SPARSE_ROW_WMMA", True, False),
        ("ExptOffsSum", None, False),
        ("ExptData", None, False),
    ),
)
def test_malformed_witness(key, bad, fc1):
    call, _, _, _ = actual_wrapper()
    row = call(fc1=fc1, streamed_pair=True)
    row[key] = bad
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, streamed_pair=True)[(row["grid_m"] * row["grid_n"],)](
            **row
        )


@pytest.mark.parametrize("bad", (0, 1, "true", None))
def test_mode_bool(bad):
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, streamed_pair=bad)
