# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Actual public-wrapper provenance, default-off and frozen B12 parity."""

from copy import deepcopy
from functools import lru_cache
import subprocess

import pytest
import torch

from ow_bench.fc1_row8_n_bound_dispatch import ROOT, actual_wrapper, scalar_signature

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
    result.pop("WEIGHT_N_LIMIT", None)
    result.pop("FC1_EPILOGUE_ROW8", None)
    result.update(
        {
            key: (str(value.dtype), tuple(value.shape), tuple(value.stride()))
            for key, value in row.items()
            if isinstance(value, torch.Tensor)
        }
    )
    return result


@pytest.mark.parametrize("batch", (8, 44, 48, 168, 256))
@pytest.mark.parametrize("fc1", (False, True))
@pytest.mark.parametrize("declared_n", (None, 2880))
def test_disabled_and_unsupported_match_frozen_B12(batch, fc1, declared_n):
    source, kernel_source = frozen_sources()
    frozen, _, _, _ = actual_wrapper(source=source, kernel_source=kernel_source)
    candidate, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    arguments = dict(batch=batch, fc1=fc1, declared_n=declared_n)
    expected = signature(frozen(**arguments))
    for enabled in (False, True):
        row = candidate(**arguments, weight_n_bound=enabled)
        assert signature(row) == expected
        assert type(row["WEIGHT_N_LIMIT"]) is int
        assert row["WEIGHT_N_LIMIT"] == (
            2880 if enabled and fc1 and batch == 168 and declared_n == 2880 else 0
        )
        assert cached == before


@pytest.mark.parametrize(
    "arguments",
    (
        dict(declared_n=None),
        dict(declared_n=0),
        dict(declared_n=2879),
        dict(declared_n=2880.0),
        dict(paired=False),
        dict(buffers=1),
        dict(buffers=2),
        dict(flags={"_GPT_OSS_SPARSE_FC1_WMMA": False}),
        dict(flags={"_GPT_OSS_SPARSE_FC1_EPILOGUE": False}),
        dict(flags={"get_arch": lambda: "gfx1250-strict"}),
        dict(n_override=5888),
        dict(k_override=3072),
        dict(options={"out_dtype": torch.bfloat16}),
        dict(options={"gammas": torch.empty(672, dtype=torch.float32, device="meta")}),
        dict(config_override=lambda c: c | {"persistent_iters": 0}),
    ),
)
def test_actual_wrapper_exclusions_preserve_launch(arguments):
    call, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    off = call(**arguments, weight_n_bound=False)
    on = call(**arguments, weight_n_bound=True)
    assert signature(on) == signature(off)
    assert on["WEIGHT_N_LIMIT"] == off["WEIGHT_N_LIMIT"] == 0
    assert cached == before


def test_primary_changes_only_declared_descriptor_limit():
    call, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    off, on = call(), call(weight_n_bound=True)
    assert signature(on) == signature(off)
    assert off["WEIGHT_N_LIMIT"] == 0 and on["WEIGHT_N_LIMIT"] == 2880
    assert all(
        on[key]
        for key in (
            "SPARSE_ROW_WMMA",
            "SPARSE_ROW_EPILOGUE",
            "PACKED_EPILOGUE_STORE",
            "ZERO_PAD_N",
        )
    )
    assert (
        on["BLOCK_M"],
        on["BLOCK_N"],
        on["BLOCK_K"],
        on["NUM_BUFFERS"],
        on["grid_n"],
    ) == (32, 128, 128, 3, 23)
    assert cached == before


@pytest.mark.parametrize("batch", (8, 44, 48, 168, 256))
@pytest.mark.parametrize("fc1", (False, True))
@pytest.mark.parametrize("declared_n", (None, 0, 2879, 2880, 2880.0, 5760))
@pytest.mark.parametrize(
    "n_bound,row8", ((False, False), (True, False), (False, True), (True, True))
)
def test_all_four_modes_preserve_each_frozen_selector(
    batch, fc1, declared_n, n_bound, row8
):
    n_sources = tuple(
        subprocess.check_output(
            ["git", "show", "74d6cd2a96de7301a4c87ef0f86de31370e5c18d:" + path],
            cwd=ROOT,
        ).decode()
        for path in (
            "aiter/ops/triton/moe/moe_op_gemm_a8w4.py",
            "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py",
        )
    )
    r_sources = tuple(
        subprocess.check_output(
            ["git", "show", "d042aa94c40abf5cbe70da19da71f02e4b6c9325:" + path],
            cwd=ROOT,
        ).decode()
        for path in (
            "aiter/ops/triton/moe/moe_op_gemm_a8w4.py",
            "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py",
        )
    )
    n_call, _, _, _ = actual_wrapper(source=n_sources[0], kernel_source=n_sources[1])
    r_call, _, _, _ = actual_wrapper(source=r_sources[0], kernel_source=r_sources[1])
    b_source, b_kernel = frozen_sources()
    b_call, _, _, _ = actual_wrapper(source=b_source, kernel_source=b_kernel)
    candidate, _, config, _ = actual_wrapper()
    before = deepcopy(config)
    args = dict(batch=batch, fc1=fc1, declared_n=declared_n)
    n = n_call(**args, weight_n_bound=n_bound)
    r = r_call(**args, row8=row8)
    actual = candidate(**args, weight_n_bound=n_bound, row8=row8)
    assert (
        signature(actual) == signature(b_call(**args)) == signature(n) == signature(r)
    )
    assert type(actual["WEIGHT_N_LIMIT"]) is int
    assert type(actual["FC1_EPILOGUE_ROW8"]) is bool
    assert actual["WEIGHT_N_LIMIT"] == n["WEIGHT_N_LIMIT"]
    assert actual["FC1_EPILOGUE_ROW8"] is r["FC1_EPILOGUE_ROW8"]
    assert config == before
