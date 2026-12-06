# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Typed grouped-order and retained B13 witnesses, with separate gamma contexts."""
import pytest
import torch
from ow_bench.fc2_group_order_common import LaunchAudit
from ow_bench.fc2_group_order_dispatch import actual_wrapper


class Kernel:
    arg_names = ()

    def __getitem__(self, grid):
        return lambda *pos, **kw: None


@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("gamma_dtype", (torch.float32, torch.bfloat16))
def test_actual_launch_witnesses(enabled, gamma_dtype):
    call, _, _, _ = actual_wrapper()
    audit = LaunchAudit(Kernel(), 3, group_order=enabled)
    rows = (
        call(group_order=enabled),
        call(
            fc1=False,
            group_order=enabled,
            options={"gammas": torch.empty(672, dtype=gamma_dtype, device="meta")},
        ),
    )
    for row in rows:
        audit[(row["grid_m"] * row["grid_n"],)](**row)
    result = audit.summary()
    assert result["selected_fc1_weight_n_bound"] is result["selected_fc1_row8"] is True
    assert result["selected_fc2_group_order"] is enabled
    assert result["weight_n_2880_launches"] == result["row8_fc1_launches"] == 1
    assert result["grouped_fc2_launches"] == int(enabled)
    assert [r["gamma_dtype"] for r in result["records"]] == [None, str(gamma_dtype)]


@pytest.mark.parametrize(
    "key,bad,fc1",
    (
        ("FC2_ROW_GROUP", 1, False),
        ("FC2_ROW_GROUP", True, False),
        ("FC2_ROW_GROUP", 4, False),
        ("FC2_ROW_GROUP", 8, False),
        ("FC2_ROW_GROUP", 8, True),
        ("FC2_STATIC_GRID", (0, 0), False),
        ("FC2_STATIC_GRID", (161, 12), False),
        ("FC2_STATIC_GRID", [162, 12], False),
        ("WEIGHT_N_LIMIT", 0, True),
        ("FC1_EPILOGUE_ROW8", False, True),
        ("ExptOffsSum", None, False),
        ("ExptData", None, False),
    ),
)
def test_malformed_witness(key, bad, fc1):
    call, _, _, _ = actual_wrapper()
    row = call(fc1=fc1, group_order=True)
    row[key] = bad
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, group_order=True)[(row["grid_m"] * row["grid_n"],)](
            **row
        )


@pytest.mark.parametrize("bad", (0, 1, "true", None))
def test_real_mode_bool(bad):
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, group_order=bad)
