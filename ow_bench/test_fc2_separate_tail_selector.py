# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Execute the public dispatch and require stock fallthrough outside scope."""

import ast
from copy import deepcopy
import itertools
import subprocess

import pytest
import torch

from ow_bench.fc2_streamed_pair_x_dispatch import (
    ROOT,
    KERNEL,
    WRAPPER,
    actual_wrapper,
    scalar_signature,
)

BASE = "f409f7cca7247b5ae5abc1f396dae883acaafbb3"


def old(path):
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "show", BASE + ":" + str(path.relative_to(ROOT))],
        text=True,
    )


@pytest.mark.parametrize(
    "batch,fc1,general,paired",
    itertools.product(
        (1, 8, 32, 44, 48, 128, 168, 169, 256),
        (False, True),
        (False, True),
        (False, True),
    ),
)
def test_default_dispatch_exact(batch, fc1, general, paired):
    actual, _, _, _ = actual_wrapper(allow_launch_sequence=True)
    baseline, _, _, _ = actual_wrapper(source=old(WRAPPER), kernel_source=old(KERNEL))
    kwargs = dict(batch=batch, fc1=fc1, general=general, paired=paired)
    (row,) = actual(**kwargs)
    ref = baseline(**kwargs)
    values = scalar_signature(row)
    assert values.pop("FC2_N_TILE_OFFSET") == 0
    assert values == scalar_signature(ref)
    for name, tensor in row.items():
        if isinstance(tensor, torch.Tensor):
            assert (tensor.shape, tensor.stride(), tensor.dtype) == (
                ref[name].shape,
                ref[name].stride(),
                ref[name].dtype,
            )


def test_selected_sequence():
    call, _, config, _ = actual_wrapper(allow_launch_sequence=True)
    original = deepcopy(config)
    rows = call(fc1=False, flags={"_FC2_SEPARATE_N_TAIL": True})
    assert [(r["BLOCK_N"], r["grid_n"], r["FC2_N_TILE_OFFSET"]) for r in rows] == [
        (256, 11, 0),
        (64, 1, 44),
    ]
    assert rows[0].keys() == rows[1].keys()
    for name, value in rows[0].items():
        if name not in {"BLOCK_N", "grid_n", "FC2_N_TILE_OFFSET"}:
            assert (
                value is rows[1][name]
                if isinstance(value, torch.Tensor)
                else value == rows[1][name]
            )
    assert config == original


@pytest.mark.parametrize(
    "kind,value",
    (
        ("batch", 44),
        ("batch", 48),
        ("batch", 128),
        ("batch", 169),
        ("fc1", True),
        ("metadata", False),
        ("k_override", 2944),
        ("n_override", 2816),
        ("flags", {"_FC2_SEPARATE_N_TAIL": False}),
        ("options", {"zero_padded_K": None}),
        ("options", {"zero_padded_K": 1408}),
        ("options", {"unpadded_K": 1535}),
        ("options", {"out_dtype": torch.float32}),
        (
            "options",
            {"quant_static_scale": torch.empty((), dtype=torch.float32, device="meta")},
        ),
        ("options", {"x_static_scale": None}),
        ("options", {"gammas": torch.empty(672, dtype=torch.float16, device="meta")}),
        (
            "options",
            {
                "gammas": torch.empty_strided(
                    (672,), (2,), dtype=torch.bfloat16, device="meta"
                )
            },
        ),
        (
            "options",
            {"bias": torch.empty((128, 2880), dtype=torch.bfloat16, device="meta")},
        ),
    ),
)
def test_guard_rejection(kind, value):
    call, _, _, _ = actual_wrapper(allow_launch_sequence=True)
    arguments = dict(fc1=False, flags={"_FC2_SEPARATE_N_TAIL": True})
    arguments[kind] = value
    (row,) = call(**arguments)
    assert row["FC2_N_TILE_OFFSET"] == 0


@pytest.mark.parametrize(
    "field,value",
    (
        ("block_n", 128),
        ("block_k", 128),
        ("num_buffers", 1),
        ("num_warps", 8),
        ("xcd_swizzle", 2),
        ("separate_n_tail", None),
        ("separate_n_tail", {}),
        ("separate_n_tail", {"block_n": 128}),
        ("separate_n_tail", {"block_n": True}),
    ),
)
def test_config_rejection(field, value):
    call, _, _, _ = actual_wrapper(allow_launch_sequence=True)
    (row,) = call(
        fc1=False,
        flags={"_FC2_SEPARATE_N_TAIL": True},
        config_override=lambda cfg: cfg | {field: value},
    )
    assert row["FC2_N_TILE_OFFSET"] == 0


@pytest.mark.parametrize(
    "field", ("hist", "token_offs_raw", "token_offs_pad", "block_pid_map")
)
@pytest.mark.parametrize("dtype", (torch.int64, torch.uint32))
def test_metadata_rejection(field, dtype):
    call, _, _, _ = actual_wrapper(allow_launch_sequence=True)
    tensor = torch.empty(
        (128 if field == "hist" else 162 if field == "block_pid_map" else 129),
        dtype=dtype,
        device="meta",
    )
    (row,) = call(
        fc1=False,
        flags={"_FC2_SEPARATE_N_TAIL": True},
        metadata_override={field: tensor},
    )
    assert row["FC2_N_TILE_OFFSET"] == 0


def test_kernel_AST_equals_offline_source():
    # The source snapshot is generated from the pinned B14 body with exactly the
    # constexpr, its guard, the tile offset and its repr key.
    tree = ast.parse(KERNEL.read_text())
    expected = ast.parse(old(KERNEL))
    fn = next(
        n for n in tree.body if getattr(n, "name", None) == "_moe_gemm_a8w4_decode"
    )
    assert fn.args.args.pop().arg == "FC2_N_TILE_OFFSET"
    assert fn.args.defaults.pop().value == 0
    assert ast.unparse(fn.body.pop(0).test) == "FC2_N_TILE_OFFSET"
    offsets = [
        n
        for n in fn.body
        if isinstance(n, ast.AugAssign) and ast.unparse(n.target) == "pid_n"
    ]
    assert len(offsets) == 1 and ast.unparse(offsets[0]) == "pid_n += FC2_N_TILE_OFFSET"
    fn.body.remove(offsets[0])
    repr_call = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and ast.unparse(n.targets[0]) == "_moe_gemm_a8w4_decode_repr"
    )
    assert repr_call.args[1].right.elts.pop().value == "FC2_N_TILE_OFFSET"
    assert ast.dump(tree, include_attributes=False) == ast.dump(
        expected, include_attributes=False
    )
