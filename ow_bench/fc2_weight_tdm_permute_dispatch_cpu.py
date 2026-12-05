#!/usr/bin/env python3
"""BRIEF v1 + Amendment1: run actual FC2 weight TDM permutation selection on meta tensors.

Only device queries, routing data and kernel launches are substituted.
The wrapper, config lookup, tensor views and output allocation execute.
"""

import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
PIN = "40c2bdd475e5b0b726394e65e3e1bc460606396e"
WRAPPER = "aiter/ops/triton/moe/moe_op_gemm_a8w4.py"
KERNEL = "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py"
CONFIG = "aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4/DEFAULT.json"


def read(path, pin=None):
    return (
        subprocess.check_output(["git", "show", f"{pin}:{path}"], cwd=ROOT, text=True)
        if pin
        else (ROOT / path).read_text()
    )


def build(source, records):
    tree = ast.parse(source)
    kernel = next(
        n
        for n in ast.parse(read(KERNEL)).body
        if isinstance(n, ast.FunctionDef) and n.name == "_moe_gemm_a8w4_decode"
    )
    names = [n.arg for n in kernel.args.args]
    defaults = {
        name: ast.literal_eval(value)
        for name, value in zip(
            names[-len(kernel.args.defaults) :], kernel.args.defaults
        )
    }

    class Launch:
        def __getitem__(self, grid):
            def capture(*pos, **kwargs):
                b = defaults | dict(zip(names, pos)) | kwargs
                assert grid == (b["grid_m"] * b["grid_n"],)
                records.append(
                    {
                        k: b[k]
                        for k in (
                            "num_tokens",
                            "N",
                            "K",
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "NUM_BUFFERS",
                            "num_warps",
                            "ROW_TILE_FACTOR",
                            "ZERO_PAD_N",
                            "WEIGHT_K_LIMIT",
                            "WEIGHT_TDM_PERMUTE",
                            "SPARSE_ROW_WMMA",
                            "SPARSE_ROW_EPILOGUE",
                            "PACKED_EPILOGUE_STORE",
                            "grid_m",
                            "grid_n",
                            "APPLY_SWIGLU",
                        )
                    }
                )

            return capture

    table = json.loads(read(CONFIG))
    env = dict(
        torch=torch,
        triton=triton,
        RoutingData=NS,
        EpCombineScatter=NS,
        get_arch=lambda: "gfx1250",
        get_moe_dispatch=lambda *_: deepcopy(table),
        _32K_MOE_UP_ROW_TILES=True,
        _GPT_OSS_SPARSE_FC1_WMMA=True,
        _GPT_OSS_SPARSE_FC1_EPILOGUE=True,
        _GPT_OSS_FC2_WEIGHT_TDM_PERMUTE=False,
        _MOE_GENERAL_FC1=True,
        _MOE_GENERAL_FC2=True,
        _MOE_GENERAL_MAX_M=672,
        _MOE_GENERAL_FC1_SHAPES={(3072, 2944): 2880, (5888, 2944): 5760},
        _MOE_GENERAL_FC2_SHAPES={(2880, 1536): 1440, (2880, 2944): 2880},
        _moe_gemm_a8w4_decode_gluon=Launch(),
        reduce_grouped=lambda y, *a, **kw: y.squeeze(0),
    )
    wanted = {
        "can_overflow_int32",
        "should_upcast_indices",
        "allocate_output",
        "m2bucket",
        "get_gluon_a8w4_ctas_per_cga",
        "get_kernel_config_gluon",
        "moe_gemm_a8w4",
    }
    functions = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    assert len(functions) == len(wanted)
    exec(compile(ast.Module(body=functions, type_ignores=[]), WRAPPER, "exec"), env)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records, parent_records = [], []
    env = build(read(WRAPPER), records)
    parent = build(read(WRAPPER, PIN), parent_records)
    scalar = torch.empty((), dtype=torch.float32, device="meta")
    cases = []
    for rows in (32, 96, 176, 192, 352, 672):
        for n, k, live in ((2880, 1536, 1440), (2880, 2944, 2880)):
            for declaration in (None, live, live - 32):
                for general in (False, True):
                    cases.append((False, rows, n, k, declaration, general))
    for rows in (32, 192, 352, 672):
        for n, k, live in ((3072, 2944, 2880), (5888, 2944, 5760)):
            for general in (False, True):
                cases.append((True, rows, n, k, live, general))
    comparisons = []
    engagements = 0
    for swiglu, rows, n, k, declaration, general in cases:
        x = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device="meta")
        weight = torch.empty_strided(
            (128, k * 8, n // 16),
            (n * k // 2, 1, k * 8),
            dtype=torch.uint8,
            device="meta",
        )
        scales = torch.empty(
            (128, n // 4, k // 32 * 4), dtype=torch.uint8, device="meta"
        )
        rd = NS(
            block_m=16,
            n_expts_tot=128,
            n_expts_act=4,
            expt_data=None,
            n_blocks=lambda m, bm: (
                m if m <= 128 else triton.cdiv(max(m - 127, 0), bm) + 127
            ),
        )
        kwargs = dict(
            swizzle_mx_scale="GFX1250_SCALE",
            out_dtype=x.dtype if swiglu else torch.bfloat16,
            apply_swiglu=swiglu,
            alpha=1.702,
            limit=7.0,
            preshuffled=True,
            backend="gluon",
        )
        kwargs["zero_padded_N" if swiglu else "zero_padded_K"] = declaration
        for namespace in (parent, env):
            namespace["_MOE_GENERAL_FC1"] = namespace["_MOE_GENERAL_FC2"] = general
        parent["moe_gemm_a8w4"](
            x,
            weight,
            None,
            scales,
            scalar,
            scalar if swiglu else None,
            None,
            rd,
            **kwargs,
        )
        old = parent_records[-1]
        for flag in (False, True):
            env["_GPT_OSS_FC2_WEIGHT_TDM_PERMUTE"] = flag
            env["moe_gemm_a8w4"](
                x,
                weight,
                None,
                scales,
                scalar,
                scalar if swiglu else None,
                None,
                rd,
                **kwargs,
            )
            actual = records[-1]
            enabled = (
                flag
                and not swiglu
                and rows == 672
                and (n, k) == (2880, 1536)
                and declaration == 1440
            )
            expected = dict(old)
            expected["WEIGHT_TDM_PERMUTE"] = enabled
            if enabled:
                engagements += 1
                assert old["WEIGHT_K_LIMIT"] == actual["WEIGHT_K_LIMIT"] == 1440
            assert actual == expected, (
                flag,
                swiglu,
                rows,
                n,
                k,
                declaration,
                general,
                actual,
                expected,
            )
            comparisons.append(
                dict(
                    flag=flag,
                    enabled=enabled,
                    swiglu=swiglu,
                    rows=rows,
                    n=n,
                    k=k,
                    declaration=declaration,
                    general=general,
                )
            )
    assert engagements == 2
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        parent=PIN,
        wrapper_sha256=hashlib.sha256(read(WRAPPER).encode()).hexdigest(),
        cases=len(cases),
        launches=len(records),
        enabled_launches=engagements,
        parent_launch_pairs=len(comparisons),
        comparisons=comparisons,
        caveat="Actual wrapper meta execution; device/routing/launch substituted. No GPU outputs, waits or energy proof.",
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "comparisons"}))


if __name__ == "__main__":
    main()
