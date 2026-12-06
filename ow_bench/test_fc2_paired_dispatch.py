# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Actual wrapper launches, all JSON buckets and primary guard exclusions."""

import ast
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch

from ow_bench.sparse_fc1_buffers_dispatch import (
    WRAPPER,
    actual_wrapper,
    scalar_signature,
)


@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("batch", (8, 44, 48, 168, 256))
@pytest.mark.parametrize("fc1", (False, True))
def test_actual_paired_dispatch(enabled, batch, fc1):
    call, ns, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    baseline = call(batch, 3, fc1=fc1, fc2_paired=False)
    row = call(batch, 3, fc1=fc1, fc2_paired=enabled)
    paired = enabled and not fc1 and batch == 168
    paired_fc1 = fc1 and batch in (44, 48, 168)
    assert row["PAIRED_FC2_WMMA"] is paired
    assert row["ROW_TILE_FACTOR"] == (2 if paired or paired_fc1 else 1)
    assert row["BLOCK_M"] == (32 if paired or paired_fc1 else 16)
    assert row["SPARSE_ROW_WMMA"] is paired_fc1
    assert row["SPARSE_ROW_EPILOGUE"] is paired_fc1
    assert row["PACKED_EPILOGUE_STORE"] is paired_fc1
    assert row["WEIGHT_K_LIMIT"] == (1440 if not fc1 and batch <= 168 else 0)
    if not paired:
        assert scalar_signature(row) == scalar_signature(baseline)
    else:
        assert scalar_signature(row) == scalar_signature(baseline) | dict(
            BLOCK_M=32, ROW_TILE_FACTOR=2, PAIRED_FC2_WMMA=True
        )
    assert cached == before


def test_six_buckets_and_generic_config_retained():
    call, ns, cached, _ = actual_wrapper()
    generic = cached["bm16_any"]
    for bucket in ("tiny", "small", "medium", "medium2", "large", "xlarge"):
        row = cached["bm16_n2880_k1536_" + bucket]
        assert {k: v for k, v in row.items() if k != "down_row_tiles"} == generic
        assert ("down_row_tiles" in row) is (bucket == "xlarge")
    assert call(168, fc1=False, fc2_paired=True)["ROW_TILE_FACTOR"] == 2


@pytest.mark.parametrize(
    "key,value", (("factor", 1), ("block_n", 128), ("block_k", 128), ("num_buffers", 1))
)
def test_config_mismatch_falls_back(key, value):
    call, ns, cached, _ = actual_wrapper()
    cached["bm16_n2880_k1536_xlarge"]["down_row_tiles"][key] = value
    row = call(168, fc1=False, fc2_paired=True)
    assert row["PAIRED_FC2_WMMA"] is False and row["BLOCK_M"] == 16


def guards():
    tree = ast.parse(WRAPPER.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "moe_gemm_a8w4"
    )
    general = next(
        n.value
        for n in fn.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "fc2_general" for t in n.targets)
    )
    weight = next(
        n.test
        for n in fn.body
        if isinstance(n, ast.If)
        and any(
            isinstance(x, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "weight_k_limit" for t in x.targets
            )
            for x in n.body
        )
    )
    pair = next(
        n.value
        for n in fn.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "paired_fc2" for t in n.targets)
    )
    return [
        compile(ast.Expression(x), "actual_public_guard", "eval")
        for x in (general, weight, pair)
    ]


@pytest.mark.parametrize(
    "alter",
    (
        "m",
        "n",
        "k",
        "bound",
        "arch",
        "block_m",
        "swiglu",
        "experts",
        "topk",
        "ctas",
        "persistent",
        "split",
        "block_k",
        "block_n",
        "buffers",
        "warps",
        "preshuffled",
        "layout",
        "out_mx",
        "x_mx",
        "x_dtype",
        "y_dtype",
        "gather",
        "ep",
        "gate_valid",
        "x_scale",
        "out_scale",
        "flag",
        "row_factor",
        "missing_config",
    ),
)
def test_actual_combined_primary_guard(alter):
    gen, weight, pair = guards()
    env = dict(
        _MOE_GENERAL_FC2=True,
        _MOE_GENERAL_MAX_M=672,
        _MOE_GENERAL_FC2_SHAPES={(2880, 1536): 1440},
        use_gluon=True,
        block_m=16,
        M=672,
        N=2880,
        K=1536,
        zero_padded_K=1440,
        apply_swiglu_matmul=False,
        routing_data=NS(n_expts_tot=128, n_expts_act=4),
        config=dict(
            num_ctas=1,
            persistent_iters=1,
            split_k=1,
            block_k=256,
            block_n=256,
            num_buffers=2,
            num_warps=4,
        ),
        preshuffled=True,
        swizzle_mx_scale="GFX1250_SCALE",
        out_mx_quant=False,
        x_has_mx=False,
        x=NS(dtype=torch.float8_e4m3fn),
        out_dtype=torch.bfloat16,
        gather_indx=None,
        ep_scatter=None,
        gate_valid=None,
        x_static_scale=object(),
        quant_static_scale=None,
        get_arch=lambda: "gfx1250",
        torch=torch,
        _PAIRED_FC2=True,
        row_tile_factor=1,
        down_tiles=dict(factor=2, block_n=256, block_k=256, num_buffers=2),
    )

    def selected():
        env["fc2_general"] = eval(gen, {}, env)
        env["weight_k_limit"] = 1440 if eval(weight, {}, env) else 0
        return eval(pair, {}, env)

    assert selected() is True
    values = dict(
        m=("M", 192),
        n=("N", 5888),
        k=("K", 2944),
        bound=("zero_padded_K", 0),
        arch=("get_arch", lambda: "gfx942"),
        block_m=("block_m", 32),
        swiglu=("apply_swiglu_matmul", True),
        preshuffled=("preshuffled", False),
        layout=("swizzle_mx_scale", None),
        out_mx=("out_mx_quant", True),
        x_mx=("x_has_mx", True),
        x_dtype=("x", NS(dtype=torch.bfloat16)),
        y_dtype=("out_dtype", torch.float32),
        gather=("gather_indx", object()),
        ep=("ep_scatter", object()),
        gate_valid=("gate_valid", object()),
        x_scale=("x_static_scale", None),
        out_scale=("quant_static_scale", object()),
        flag=("_PAIRED_FC2", False),
        row_factor=("row_tile_factor", 2),
        missing_config=("down_tiles", None),
    )
    if alter in values:
        name, value = values[alter]
        env[name] = value
    elif alter in ("experts", "topk"):
        setattr(
            env["routing_data"],
            "n_expts_tot" if alter == "experts" else "n_expts_act",
            64 if alter == "experts" else 8,
        )
    else:
        key = {
            "ctas": "num_ctas",
            "persistent": "persistent_iters",
            "split": "split_k",
            "block_k": "block_k",
            "block_n": "block_n",
            "buffers": "num_buffers",
            "warps": "num_warps",
        }[alter]
        env["config"][key] = (
            2
            if alter in ("ctas", "persistent", "split")
            else (
                128
                if alter in ("block_k", "block_n")
                else 1 if alter == "buffers" else 8
            )
        )
    assert selected() is False
