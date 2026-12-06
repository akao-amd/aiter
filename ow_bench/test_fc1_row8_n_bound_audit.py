# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Both feature witnesses from actual public-wrapper meta launches."""

import pytest
import torch

from ow_bench.fc1_row8_n_bound_common import LaunchAudit
from ow_bench.fc1_row8_n_bound_dispatch import actual_wrapper


class Kernel:
    arg_names = ()

    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


@pytest.mark.parametrize(
    "n_bound,row8", ((False, False), (True, False), (False, True), (True, True))
)
@pytest.mark.parametrize("gamma_dtype", (torch.float32, torch.bfloat16))
def test_both_witnesses_and_distinct_gamma(n_bound, row8, gamma_dtype):
    call, _, _, _ = actual_wrapper()
    audit = LaunchAudit(Kernel(), 3, weight_n_bound=n_bound, row8=row8)
    first = call(weight_n_bound=n_bound, row8=row8)
    second = call(
        fc1=False,
        weight_n_bound=n_bound,
        row8=row8,
        options={"gammas": torch.empty(672, dtype=gamma_dtype, device="meta")},
    )
    for row in (first, second):
        audit[(row["grid_m"] * row["grid_n"],)](**row)
    result = audit.summary()
    assert result["selected_fc1_weight_n_bound"] is n_bound
    assert result["selected_fc1_row8"] is row8
    assert result["weight_n_2880_launches"] == int(n_bound)
    assert result["row8_fc1_launches"] == int(row8)
    assert result["fc1_launches"] == result["fc2_launches"] == 1
    assert [r["row8"] for r in result["records"]] == [row8, False]
    assert [r["gamma_dtype"] for r in result["records"]] == [None, str(gamma_dtype)]


@pytest.mark.parametrize(
    "key,bad",
    (
        ("FC1_EPILOGUE_ROW8", 0),
        ("FC1_EPILOGUE_ROW8", 1),
        ("FC1_EPILOGUE_ROW8", "true"),
        ("WEIGHT_N_LIMIT", True),
        ("WEIGHT_N_LIMIT", 2880.0),
        ("WEIGHT_N_LIMIT", "2880"),
        ("FC1_EPILOGUE_ROW8", False),
        ("WEIGHT_N_LIMIT", 0),
    ),
)
def test_wrong_or_untyped_launch_witness_rejected(key, bad):
    call, _, _, _ = actual_wrapper()
    row = call(weight_n_bound=True, row8=True)
    row[key] = bad
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, weight_n_bound=True, row8=True)[
            (row["grid_m"] * row["grid_n"],)
        ](**row)


@pytest.mark.parametrize("feature", ("weight_n_bound", "row8"))
@pytest.mark.parametrize("bad", (0, 1, "true"))
def test_constructor_requires_real_bool(feature, bad):
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, **{feature: bad})
