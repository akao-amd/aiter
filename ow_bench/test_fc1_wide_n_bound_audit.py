# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Reject absent or changed launch geometry without executing a GPU kernel."""

from copy import deepcopy
import subprocess

import pytest

from ow_bench.fc1_wide_n_bound_common import LaunchAudit
from ow_bench.fc1_wide_n_bound_dispatch import actual_wrapper
from ow_bench.b8_audit import audit_flags
from ow_bench.fc1_wide_n_bound_dispatch import ROOT


class Kernel:
    arg_names = []

    def __getitem__(self, grid):
        return lambda **kw: None


def collect(audit, row):
    return audit[(row["grid_m"] * row["grid_n"],)](**row)


@pytest.mark.parametrize("enabled", (False, True))
def test_typed_launch_summary_keeps_both_gemm_roles(enabled):
    call, _, _, _ = actual_wrapper()
    audit = LaunchAudit(Kernel(), 3, wide_n=enabled)
    collect(audit, call(wide_n=enabled))
    collect(audit, call(fc1=False, wide_n=enabled))
    result = audit.summary()
    assert result["fc1_launches"] == result["fc2_launches"] == 1
    assert result["wide_fc1_launches"] == int(enabled)
    assert result["selected_fc1_wide_n"] is enabled
    assert result["selected_fc1_buffers"] == (2 if enabled else 3)
    assert result["zero_weight_k_1440_launches"] == 1
    assert result["weight_n_2880_launches"] == 0
    assert [r["wide_n"] for r in result["records"]] == [enabled, False]


@pytest.mark.parametrize(
    "field,bad",
    (
        ("BLOCK_N", 128),
        ("NUM_BUFFERS", 3),
        ("grid_n", 23),
        ("ZERO_PAD_N", True),
        ("ROW_TILE_FACTOR", 1),
        ("SPARSE_ROW_WMMA", False),
        ("SPARSE_ROW_EPILOGUE", False),
        ("PACKED_EPILOGUE_STORE", False),
        ("WEIGHT_K_LIMIT", 2880),
        ("WEIGHT_N_LIMIT", 2880),
        ("GatherIndx", object()),
        ("EP_SCATTER", True),
        ("HAS_MX_OUT", True),
    ),
)
def test_enabled_launch_rejects_wrong_or_missing_feature_witness(field, bad):
    call, _, _, _ = actual_wrapper()
    row = call(wide_n=True)
    row = dict(row, **{field: bad})
    with pytest.raises(AssertionError):
        collect(LaunchAudit(Kernel(), 3, wide_n=True), row)


@pytest.mark.parametrize("bad", (0, 1, None, "1"))
def test_mode_requires_a_boolean(bad):
    with pytest.raises(AssertionError):
        LaunchAudit(Kernel(), 3, wide_n=bad)


def test_wide_state_cannot_accept_the_disabled_geometry():
    call, _, _, _ = actual_wrapper()
    with pytest.raises(AssertionError):
        collect(LaunchAudit(Kernel(), 3, wide_n=True), deepcopy(call()))


@pytest.mark.parametrize("declared_n", (None, 2880))
@pytest.mark.parametrize("fc1", (False, True))
def test_shared_auditor_default_behavior_equals_B12(declared_n, fc1):
    source = subprocess.check_output(
        [
            "git",
            "show",
            "40c2bdd475e5b0b726394e65e3e1bc460606396e:ow_bench/b8_audit.py",
        ],
        cwd=ROOT,
    )
    namespace = {}
    exec(compile(source, "<B12 shared auditor>", "exec"), namespace)
    call, _, _, _ = actual_wrapper()
    bound = call(declared_n=declared_n, fc1=fc1)
    assert audit_flags(bound) == namespace["audit_flags"](bound)
