#!/usr/bin/env python3
"""BRIEF v1 + Amendment1: execute actual wrapper/config/transpose on meta tensors."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = "aiter/ops/triton/moe/moe_op_gemm_a8w4.py"
KERNEL = "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py"
CONFIG = "aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4/DEFAULT.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--general", action="store_true")
    args = parser.parse_args()
    tree = ast.parse((ROOT / KERNEL).read_text())
    records = []

    class Launch:
        def __init__(self, name):
            self.name = name
            fn = next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == name
            )
            self.names = [n.arg for n in fn.args.args]
            self.defaults = {
                name: ast.literal_eval(value)
                for name, value in zip(
                    self.names[-len(fn.args.defaults) :], fn.args.defaults
                )
            }

        def __getitem__(self, grid):
            def capture(*pos, **kwargs):
                bound = self.defaults | dict(zip(self.names, pos)) | kwargs
                persistent = self.name.endswith("persistent")
                expected_grid_n = (
                    triton.cdiv(bound["num_blocks_n"], bound["N_ITERS"])
                    if persistent
                    else bound["grid_n"]
                )
                assert grid == (bound["grid_m"] * expected_grid_n,)
                row = {
                    key: bound[key]
                    for key in (
                        "num_tokens",
                        "N",
                        "K",
                        "BLOCK_M",
                        "BLOCK_N",
                        "BLOCK_K",
                        "NUM_BUFFERS",
                        "num_warps",
                        "stride_w_e",
                        "stride_w_n",
                        "stride_w_k",
                        "WEIGHT_K_LIMIT",
                    )
                }
                row.update(
                    kernel=self.name,
                    grid=grid,
                    persistent=persistent,
                    cache=bound.get("CACHE_ACTIVATIONS", False),
                    N_ITERS=bound.get("N_ITERS", 1),
                    zero_pad_n=bound.get("ZERO_PAD_N", False),
                    sparse=bound.get("SPARSE_ROW_WMMA", False),
                    packed=bound.get("PACKED_EPILOGUE_STORE", False),
                )
                records.append(row)

            return capture

    namespace = dict(
        torch=torch,
        triton=triton,
        RoutingData=NS,
        EpCombineScatter=NS,
        get_arch=lambda: "gfx1250",
        get_moe_dispatch=lambda *a: json.loads((ROOT / CONFIG).read_text()),
        _32K_MOE_UP_ROW_TILES=True,
        _GPT_OSS_SPARSE_FC1_WMMA=True,
        _GPT_OSS_SPARSE_FC1_EPILOGUE=True,
        _GPT_OSS_FC2_ACTIVATION_CACHE=False,
        _MOE_GENERAL_FC1=args.general,
        _MOE_GENERAL_FC2=args.general,
        _MOE_GENERAL_FC1_SHAPES={(3072, 2944): 2880, (5888, 2944): 5760},
        _MOE_GENERAL_FC2_SHAPES={(2880, 1536): 1440, (2880, 2944): 2880},
        _MOE_GENERAL_MAX_M=672,
        _moe_gemm_a8w4_decode_gluon=Launch("_moe_gemm_a8w4_decode"),
        _moe_gemm_a8w4_decode_persistent_gluon=Launch(
            "_moe_gemm_a8w4_decode_persistent"
        ),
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
        n
        for n in ast.parse((ROOT / WRAPPER).read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), WRAPPER, "exec"), namespace
    )
    scale = torch.empty((), dtype=torch.float32, device="meta")
    up_w = torch.empty_strided(
        (128, 24576, 192), (4718592, 1, 24576), dtype=torch.uint8, device="meta"
    )
    up_scales = torch.empty((128, 768, 96), dtype=torch.uint8, device="meta")
    down_w = torch.empty_strided(
        (128, 12288, 180), (2211840, 1, 12288), dtype=torch.uint8, device="meta"
    )
    down_scales = torch.empty((128, 384, 90), dtype=torch.uint8, device="meta")
    cases = engaged = 0
    for batch in (8, 44, 168):
        rows = batch * 4
        rd = NS(
            block_m=16,
            n_expts_tot=128,
            n_expts_act=4,
            expt_data=None,
            n_blocks=lambda m, bm: (
                m if m <= 128 else triton.cdiv(max(m - 128 + 1, 0), bm) + 127
            ),
        )
        paired = batch == 168 or (
            args.general
            and "up_row_tiles"
            in namespace["get_kernel_config_gluon"](rows, 3072, 2944, rd)
        )
        for flag in (False, True):
            namespace["_GPT_OSS_FC2_ACTIVATION_CACHE"] = flag
            for declared in (False, True):
                for bias_on in (False, True):
                    for gamma_on in (False, True):
                        x = torch.empty(
                            (rows, 2944), dtype=torch.float8_e4m3fn, device="meta"
                        )
                        bias = (
                            torch.empty((128, 3072), dtype=torch.float32, device="meta")
                            if bias_on
                            else None
                        )
                        namespace["moe_gemm_a8w4"](
                            x,
                            up_w,
                            None,
                            up_scales,
                            scale,
                            scale,
                            bias,
                            rd,
                            swizzle_mx_scale="GFX1250_SCALE",
                            out_dtype=x.dtype,
                            apply_swiglu=True,
                            alpha=1.702,
                            limit=7.0,
                            preshuffled=True,
                            backend="gluon",
                            zero_padded_N=2880,
                        )
                        row = records[-1]
                        assert not row["persistent"] and not row["cache"]
                        assert row["WEIGHT_K_LIMIT"] == 0 and row["zero_pad_n"] == (
                            paired
                        ), (batch, args.general, row)
                        assert row["sparse"] == row["packed"] == (paired)
                        x = torch.empty(
                            (rows, 1536), dtype=torch.float8_e4m3fn, device="meta"
                        )
                        bias = (
                            torch.empty((128, 2880), dtype=torch.float32, device="meta")
                            if bias_on
                            else None
                        )
                        gamma = (
                            torch.empty((rows,), dtype=torch.float32, device="meta")
                            if gamma_on
                            else None
                        )
                        namespace["moe_gemm_a8w4"](
                            x,
                            down_w,
                            None,
                            down_scales,
                            scale,
                            None,
                            bias,
                            rd,
                            swizzle_mx_scale="GFX1250_SCALE",
                            out_dtype=torch.bfloat16,
                            gammas=gamma,
                            preshuffled=True,
                            backend="gluon",
                            zero_padded_K=1440 if declared else None,
                        )
                        row = records[-1]
                        expected = flag and declared and batch == 168
                        assert row["cache"] == row["persistent"] == expected
                        assert row["N_ITERS"] == (2 if expected else 1)
                        assert row["NUM_BUFFERS"] == (1 if expected else 2)
                        assert row["WEIGHT_K_LIMIT"] == (
                            1440 if declared and (batch == 168 or args.general) else 0
                        )
                        assert (
                            row["stride_w_e"],
                            row["stride_w_n"],
                            row["stride_w_k"],
                        ) == (2211840, 12288, 1)
                        engaged += int(expected)
                        cases += 1
    without_cache_config = json.loads((ROOT / CONFIG).read_text())
    for value in without_cache_config.values():
        value.pop("activation_cache_iters", None)
    namespace["get_moe_dispatch"] = lambda *a: without_cache_config
    for flag in (False, True):
        namespace["_GPT_OSS_FC2_ACTIVATION_CACHE"] = flag
        namespace["moe_gemm_a8w4"](
            x,
            down_w,
            None,
            down_scales,
            scale,
            None,
            bias,
            rd,
            swizzle_mx_scale="GFX1250_SCALE",
            out_dtype=torch.bfloat16,
            gammas=gamma,
            preshuffled=True,
            backend="gluon",
            zero_padded_K=1440,
        )
        assert not records[-1]["cache"] and not records[-1]["persistent"]
        assert records[-1]["WEIGHT_K_LIMIT"] == 1440
        cases += 1
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        actual_wrapper_cases=cases,
        launch_records=len(records),
        cached_primary_launches=engaged,
        B12_general_flags=args.general,
        records=records,
        caveat="Actual wrapper/config/allocation/transpose with meta tensors; GPU launches are substituted.",
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))


if __name__ == "__main__":
    main()
