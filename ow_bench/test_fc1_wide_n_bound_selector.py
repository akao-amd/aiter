# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Actual wider-FC1 selector, frozen B12 parity and cached-config ownership."""

from copy import deepcopy
from functools import lru_cache
import subprocess

import pytest
import torch

from ow_bench.fc1_wide_n_bound_dispatch import ROOT, actual_wrapper, scalar_signature


PIN = "40c2bdd475e5b0b726394e65e3e1bc460606396e"


@lru_cache(maxsize=1)
def frozen_sources():
    return tuple(
        subprocess.check_output(["git", "show", PIN + ":" + path], cwd=ROOT).decode()
        for path in (
            "aiter/ops/triton/moe/moe_op_gemm_a8w4.py",
            "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py",
        )
    )


def signature(row):
    result = scalar_signature(row)
    result.update(
        {
            key: (str(value.dtype), tuple(value.shape), tuple(value.stride()))
            for key, value in row.items()
            if isinstance(value, torch.Tensor)
        }
    )
    result["WEIGHT_N_LIMIT"] = row.get("WEIGHT_N_LIMIT", 0)
    return result


@pytest.mark.parametrize("batch", (8, 44, 48, 168, 256))
@pytest.mark.parametrize("fc1", (False, True))
@pytest.mark.parametrize("declared_n", (None, 2880, 2880.0))
def test_actual_wrapper_disabled_and_unsupported_match_B12(batch, fc1, declared_n):
    wrapper, shader = frozen_sources()
    frozen, _, _, _ = actual_wrapper(source=wrapper, kernel_source=shader)
    candidate, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    args = dict(batch=batch, fc1=fc1, declared_n=declared_n)
    expected = signature(frozen(**args))
    assert signature(candidate(**args)) == expected
    if not (batch == 168 and fc1 and type(declared_n) is int and declared_n == 2880):
        assert signature(candidate(**args, wide_n=True)) == expected
    assert cached == before


@pytest.mark.parametrize(
    "arguments",
    (
        dict(declared_n=None),
        dict(declared_n=0),
        dict(declared_n=2879),
        dict(declared_n=2880.0),
        dict(declared_n=True),
        dict(paired=False),
        dict(buffers=1),
        dict(buffers=2),
        dict(general=False, declared_n=None),
        dict(flags={"_GPT_OSS_SPARSE_FC1_WMMA": False}),
        dict(flags={"_GPT_OSS_SPARSE_FC1_EPILOGUE": False}),
        dict(flags={"get_arch": lambda: "gfx1250-strict"}),
        dict(n_override=5888),
        dict(k_override=3072),
        dict(options={"out_dtype": torch.bfloat16}),
        dict(options={"gammas": torch.empty(672, dtype=torch.float32, device="meta")}),
        dict(config_override=lambda c: c | {"persistent_iters": 0}),
        dict(config_override=lambda c: c | {"xcd_swizzle": 2}),
        dict(config_override=lambda c: c | {"num_ctas": 2}),
        dict(config_override=lambda c: c | {"num_warps": 8}),
        dict(
            config_override=lambda c: {
                k: v for k, v in c.items() if k != "wide_up_row_tiles"
            }
        ),
    ),
)
def test_actual_wrapper_exclusions_preserve_every_launch_field(arguments):
    call, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    off, on = call(**arguments), call(**arguments, wide_n=True)
    assert signature(on) == signature(off)
    assert cached == before


def test_wide_primary_changes_only_tile_buffers_grid_and_owner():
    call, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    off, on = call(), call(wide_n=True)
    a, b = signature(off), signature(on)
    changed = {name for name in a if a[name] != b[name]}
    assert changed == {"BLOCK_N", "NUM_BUFFERS", "grid_n", "ZERO_PAD_N"}
    assert tuple(
        on[k]
        for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS", "num_warps", "grid_n")
    ) == (32, 256, 128, 2, 4, 12)
    assert on["ZERO_PAD_N"] is False
    assert tuple(
        off[k]
        for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS", "num_warps", "grid_n")
    ) == (32, 128, 128, 3, 4, 23)
    assert all(
        on[k]
        for k in ("SPARSE_ROW_WMMA", "SPARSE_ROW_EPILOGUE", "PACKED_EPILOGUE_STORE")
    )
    assert on["WEIGHT_K_LIMIT"] == 0
    assert tuple(on["Y"].shape) == (1, 672, 1536)
    assert cached == before


def test_general_flag_does_not_change_the_exact_primary_wide_selection():
    call, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    assert signature(call(wide_n=True, general=False)) == signature(
        call(wide_n=True, general=True)
    )
    assert cached == before
