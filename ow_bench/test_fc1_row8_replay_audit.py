# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Check launch witnesses using actual public-wrapper meta launches."""

import pytest
import torch

from ow_bench.fc1_row8_replay_common import LaunchAudit
from ow_bench.fc1_row8_replay_dispatch import actual_wrapper


class Kernel:
    arg_names = ()

    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


@pytest.mark.parametrize("mode", (False, True))
@pytest.mark.parametrize("gamma_dtype", (torch.float32, torch.bfloat16))
def test_launch_witnesses_include_mode_and_distinct_fc2_gamma(mode, gamma_dtype):
    call, _, _, _ = actual_wrapper()
    audit = LaunchAudit(Kernel(), 3, row8=mode)
    first = call(row8=mode)
    second = call(
        fc1=False,
        row8=mode,
        options={"gammas": torch.empty(672, dtype=gamma_dtype, device="meta")},
    )
    for row in (first, second):
        audit[(row["grid_m"] * row["grid_n"],)](**row)
    result = audit.summary()
    assert result["selected_fc1_epilogue_row8"] is mode
    assert result["row8_launches"] == int(mode)
    assert result["fc1_launches"] == result["fc2_launches"] == 1
    assert [r["fc1_epilogue_row8"] for r in result["records"]] == [mode, False]
    assert [r["gamma_dtype"] for r in result["records"]] == [None, str(gamma_dtype)]


@pytest.mark.parametrize("bad", (0, 1, "true"))
def test_non_boolean_launch_selector_rejected(bad):
    call, _, _, _ = actual_wrapper()
    row = call(row8=True)
    row["FC1_EPILOGUE_ROW8"] = bad
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, row8=True)[(row["grid_m"] * row["grid_n"],)](**row)


@pytest.mark.parametrize("mode", (False, True))
def test_wrong_launch_mode_rejected(mode):
    call, _, _, _ = actual_wrapper()
    row = call(row8=not mode)
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, row8=mode)[(row["grid_m"] * row["grid_n"],)](**row)
