# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Previously measured public-wrapper guard, default-off and frozen B12 parity."""

from copy import deepcopy
from functools import lru_cache
import subprocess

import pytest
import torch

from ow_bench.fc1_row8_replay_dispatch import ROOT, actual_wrapper, scalar_signature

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
        row = candidate(**arguments, row8=enabled)
        assert signature(row) == expected
        assert type(row["FC1_EPILOGUE_ROW8"]) is bool
        assert row["FC1_EPILOGUE_ROW8"] == (
            bool(enabled and fc1 and batch == 168 and declared_n == 2880)
        )
        assert cached == before


@pytest.mark.parametrize(
    "arguments",
    (
        dict(declared_n=None),
        dict(declared_n=0),
        dict(declared_n=2879),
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
    off = call(**arguments, row8=False)
    on = call(**arguments, row8=True)
    assert signature(on) == signature(off)
    assert on["FC1_EPILOGUE_ROW8"] is off["FC1_EPILOGUE_ROW8"] is False
    assert cached == before


def test_primary_changes_only_row8_epilogue_selection():
    call, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    off, on = call(), call(row8=True)
    assert signature(on) == signature(off)
    assert off["FC1_EPILOGUE_ROW8"] is False and on["FC1_EPILOGUE_ROW8"] is True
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


def test_inherited_float_padding_declaration_preserves_selection():
    call, _, _, _ = actual_wrapper()
    assert call(declared_n=2880.0, row8=True)["FC1_EPILOGUE_ROW8"] is True
