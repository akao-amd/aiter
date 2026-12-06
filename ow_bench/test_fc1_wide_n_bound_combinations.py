# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Independent feature selection, correlated geometry and flag restoration."""

import ast
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
import itertools
import subprocess
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from ow_bench import fc1_wide_n_bound_reference as ref
from ow_bench.fc1_wide_n_bound_common import LaunchAudit
from ow_bench.fc1_wide_n_bound_dispatch import KERNEL, ROOT, actual_wrapper
from ow_bench.test_fc1_wide_n_bound_selector import signature


MODES = tuple(itertools.product((False, True), repeat=2))
PINS = (
    "40c2bdd475e5b0b726394e65e3e1bc460606396e",
    "08c61e8aef99ea2b5c14975358372d086bc1ee09",
    "74d6cd2a96de7301a4c87ef0f86de31370e5c18d",
)


@lru_cache(maxsize=1)
def frozen_wrappers():
    wrappers = []
    for pin in PINS:
        sources = [
            subprocess.check_output(["git", "show", pin + ":" + path], cwd=ROOT)
            for path in (
                "aiter/ops/triton/moe/moe_op_gemm_a8w4.py",
                "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py",
            )
        ]
        wrappers.append(actual_wrapper(source=sources[0], kernel_source=sources[1])[0])
    return tuple(wrappers)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("batch", (8, 44, 48, 168, 256))
@pytest.mark.parametrize("fc1", (False, True))
@pytest.mark.parametrize("declared", (None, 0, 2880, 2880.0, True))
@pytest.mark.parametrize("general", (False, True))
def test_four_modes_match_frozen_topics(mode, batch, fc1, declared, general):
    narrow, wide, bound = frozen_wrappers()
    candidate, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    args = dict(batch=batch, fc1=fc1, declared_n=declared, general=general)
    wflag, nflag = mode
    if wflag:
        expected = wide(**args, wide_n=True)
        if signature(expected) != signature(wide(**args)):
            expected["WEIGHT_N_LIMIT"] = 2880 if nflag else 0
        elif nflag:
            expected = bound(**args, weight_n_bound=True)
    else:
        expected = bound(**args, weight_n_bound=True) if nflag else narrow(**args)
    actual = candidate(**args, wide_n=wflag, weight_n_bound=nflag)
    assert signature(actual) == signature(expected)
    assert type(actual["WEIGHT_N_LIMIT"]) is int
    assert cached == before


def force_wide(config):
    result = deepcopy(config)
    result["up_row_tiles"].update(block_n=256, num_buffers=2)
    return result


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "args",
    (
        dict(config_override=force_wide),
        dict(buffers=2),
        dict(paired=False),
        dict(options={"out_dtype": torch.bfloat16}),
        dict(options={"gammas": torch.empty(672, device="meta")}),
        dict(config_override=lambda c: c | {"num_warps": 8}),
        dict(config_override=lambda c: c | {"num_ctas": 2}),
        dict(config_override=lambda c: c | {"persistent_iters": 0}),
    ),
)
def test_forced_geometry_cannot_supply_padding_provenance(mode, args):
    call, _, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    row = call(**args, wide_n=mode[0], weight_n_bound=mode[1])
    assert row["WEIGHT_N_LIMIT"] == 0
    assert cached == before


class Kernel:
    arg_names = []

    def __getitem__(self, grid):
        return lambda **kwargs: None


@pytest.mark.parametrize("mode", MODES)
def test_four_mode_launch_witnesses(mode):
    call, _, _, _ = actual_wrapper()
    audit = LaunchAudit(Kernel(), 3, wide_n=mode[0], weight_n_bound=mode[1])
    for fc1 in (True, False):
        row = call(fc1=fc1, wide_n=mode[0], weight_n_bound=mode[1])
        audit[(row["grid_m"] * row["grid_n"],)](**row)
    result = audit.summary()
    assert result["selected_fc1_wide_n"] is mode[0]
    assert result["selected_fc1_weight_n_bound"] is mode[1]
    assert result["weight_n_2880_launches"] == int(mode[1])
    assert result["wide_fc1_launches"] == int(mode[0])
    assert result["zero_weight_k_1440_launches"] == 1
    assert result["records"][1]["weight_n_limit"] == 0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("raises", (False, True))
def test_selected_restores_independent_flags_and_frontend(
    mode, raises, monkeypatch, tmp_path
):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "tc"))
    candidate = NS(
        _GPT_OSS_FC1_WIDE_N=True, _FC1_WEIGHT_N_BOUND=False, moe_gemm_a8w4=object()
    )
    route, quant = object(), object()

    def importer():
        return route, candidate.moe_gemm_a8w4, quant

    front = NS(_FUSED_GATHER_QUANT=False, _import_aiter_w4a8=importer)
    auditor = ref.gate.LaunchAudit

    @contextmanager
    def config(*args):
        yield

    with patch.object(ref.gate, "b12_config", config):
        try:
            with ref.selected(front, candidate, route, False, flags=mode):
                assert candidate._GPT_OSS_FC1_WIDE_N is mode[0]
                assert candidate._FC1_WEIGHT_N_BOUND is mode[1]
                assert ref.gate.LaunchAudit.keywords == dict(
                    wide_n=mode[0], weight_n_bound=mode[1]
                )
                if raises:
                    raise RuntimeError("capture failed")
        except RuntimeError as error:
            assert raises and str(error) == "capture failed"
    assert candidate._GPT_OSS_FC1_WIDE_N is True
    assert candidate._FC1_WEIGHT_N_BOUND is False
    assert front._import_aiter_w4a8 is importer
    assert front._FUSED_GATHER_QUANT is False
    assert ref.gate.LaunchAudit is auditor


@pytest.mark.parametrize(
    "bad", ((0, False), (False, 1), [False, False], (False,), None)
)
def test_explicit_flag_tuple_is_strict(bad):
    if bad is None:
        with pytest.raises(AssertionError):
            with ref.selected(None, None, None, True, flags=(False, False)):
                pass
    else:
        with pytest.raises(AssertionError):
            with ref.selected(None, None, None, False, flags=bad):
                pass


def static_guard(row):
    guard = next(
        n
        for n in ast.walk(ast.parse(KERNEL.read_text()))
        if isinstance(n, ast.If) and ast.unparse(n.test) == "WEIGHT_N_LIMIT"
    )
    fp8 = object()

    def require(value):
        assert value

    context = row | dict(
        gl=NS(static_assert=require, float8e4nv=fp8),
        is_x_microscaled=False,
        X=NS(dtype=NS(element_ty=fp8)),
        Y=NS(dtype=NS(element_ty=fp8)),
    )
    exec(
        compile(ast.Module(body=[guard], type_ignores=[]), "<constexpr guard>", "exec"),
        context,
    )


@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.parametrize(
    "field,bad",
    (
        ("WEIGHT_N_LIMIT", 1440),
        ("BLOCK_M", 16),
        ("BLOCK_K", 256),
        ("num_warps", 8),
        ("XCD_SWIZZLE", 2),
        ("ROW_TILE_FACTOR", 1),
        ("PRESHUFFLED", False),
        ("CLAMP_BOUNDS", True),
        ("WEIGHT_K_LIMIT", 1440),
        ("SPARSE_ROW_WMMA", False),
        ("SPARSE_ROW_EPILOGUE", False),
        ("PACKED_EPILOGUE_STORE", False),
        ("Gammas", object()),
        ("GatherIndx", object()),
        ("HAS_MX_OUT", True),
        ("EP_SCATTER", True),
        ("X_static_scale", None),
        ("Quant_static_scale", None),
        ("NUM_BUFFERS", 1),
        ("BLOCK_N", 512),
    ),
)
def test_shader_rejects_unsupported_bound_context(wide, field, bad):
    call, _, _, _ = actual_wrapper()
    row = call(wide_n=wide, weight_n_bound=True)
    static_guard(row)
    with pytest.raises(AssertionError):
        static_guard(row | {field: bad})


@pytest.mark.parametrize("wide", (False, True))
def test_shader_requires_geometry_correlated_with_tail_owner(wide):
    call, _, _, _ = actual_wrapper()
    row = call(wide_n=wide, weight_n_bound=True)
    static_guard(row)
    with pytest.raises(AssertionError):
        static_guard(row | {"ZERO_PAD_N": not row["ZERO_PAD_N"]})


def test_full_wide_output_owners_and_live_weight_columns():
    call, _, _, _ = actual_wrapper()
    row = call(wide_n=True, weight_n_bound=True)
    block_n, grid_n = row["BLOCK_N"], row["grid_n"]
    output = [
        n
        for tile in range(grid_n)
        for n in range(tile * block_n // 2, (tile + 1) * block_n // 2)
    ]
    live = [
        n
        for tile in range(grid_n)
        for n in range(tile * block_n, (tile + 1) * block_n)
        if n < row["WEIGHT_N_LIMIT"]
    ]
    assert output == list(range(row["Y"].shape[-1])) == list(range(1536))
    assert live == list(range(2880))
    assert row["ZERO_PAD_N"] is False
