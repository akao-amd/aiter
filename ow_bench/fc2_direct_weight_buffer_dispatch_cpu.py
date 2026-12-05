#!/usr/bin/env python3
"""BRIEF v1 + Amendment1: execute B12 direct FC2 weight loads dispatch on meta tensors.

The wrapper, config selection, weight transpose and output allocation run
unchanged. Only device queries, routing metadata and the GPU launch are
substituted. No GPU numerics or performance claim follows from this check.
"""

import argparse
import ast
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = "aiter/ops/triton/moe/moe_op_gemm_a8w4.py"
KERNEL = "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py"
CONFIG = "aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4/DEFAULT.json"


def read(path, pin):
    return (
        subprocess.check_output(["git", "show", f"{pin}:{path}"], cwd=ROOT, text=True)
        if pin
        else (ROOT / path).read_text()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    parser.add_argument("--expect-primary", type=int, choices=(0, 2880), default=2880)
    parser.add_argument("--check-fc2", action="store_true")
    parser.add_argument("--direct-weight-buffer-fc2", action="store_true")
    parser.add_argument("--check-general", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.direct_weight_buffer_fc2 or args.check_fc2
    tree = ast.parse(read(WRAPPER, args.pin))
    kernel = next(
        n
        for n in ast.parse(read(KERNEL, args.pin)).body
        if isinstance(n, ast.FunctionDef) and n.name == "_moe_gemm_a8w4_decode"
    )
    names = [n.arg for n in kernel.args.args]
    defaults = {
        name: ast.literal_eval(value)
        for name, value in zip(
            names[-len(kernel.args.defaults) :], kernel.args.defaults
        )
    }
    records = []

    class Launch:
        def __getitem__(self, grid):
            def capture(*pos, **kwargs):
                bound = defaults | dict(zip(names, pos)) | kwargs
                assert grid == (bound["grid_m"] * bound["grid_n"],)
                bound.setdefault("DIRECT_WEIGHT_BUFFER", False)
                records.append(
                    {
                        key: bound[key]
                        for key in (
                            "num_tokens",
                            "N",
                            "K",
                            "stride_x_m",
                            "stride_w_e",
                            "stride_w_n",
                            "stride_w_k",
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "NUM_BUFFERS",
                            "num_warps",
                            "ROW_TILE_FACTOR",
                            "ZERO_PAD_N",
                            "WEIGHT_K_LIMIT",
                            "DIRECT_WEIGHT_BUFFER",
                            "SPARSE_ROW_WMMA",
                            "SPARSE_ROW_EPILOGUE",
                            "PACKED_EPILOGUE_STORE",
                            "grid_n",
                        )
                    }
                )

            return capture

    tuned = json.loads(read(CONFIG, args.pin))
    namespace = dict(
        torch=torch,
        triton=triton,
        RoutingData=NS,
        EpCombineScatter=NS,
        get_arch=lambda: "gfx1250",
        get_moe_dispatch=lambda *a: tuned,
        _32K_MOE_UP_ROW_TILES=True,
        _GPT_OSS_SPARSE_FC1_WMMA=True,
        _GPT_OSS_SPARSE_FC1_EPILOGUE=True,
        _GPT_OSS_FC2_LOW_BUFFER=False,
        _GPT_OSS_FC2_DIRECT_WEIGHT_BUFFER=args.direct_weight_buffer_fc2,
        _MOE_GENERAL_FC1=False,
        _MOE_GENERAL_FC2=False,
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
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), WRAPPER, "exec"), namespace
    )
    scale = torch.empty((), dtype=torch.float32, device="meta")
    # Real preshuffled FC1 storage, before the wrapper's transpose.
    weights = torch.empty_strided(
        (128, 24576, 192), (4718592, 1, 24576), dtype=torch.uint8, device="meta"
    )
    scales = torch.empty((128, 768, 96), dtype=torch.uint8, device="meta")
    for batch in (8, 44, 168):
        for wmma in (False, True):
            for epilogue in (False, True):
                for zero in (False, True):
                    for declared in (False, True):
                        namespace["_GPT_OSS_SPARSE_FC1_WMMA"] = wmma
                        namespace["_GPT_OSS_SPARSE_FC1_EPILOGUE"] = epilogue
                        x = torch.empty(
                            (batch * 4, 2944), dtype=torch.float8_e4m3fn, device="meta"
                        )
                        rd = NS(
                            block_m=16,
                            n_expts_tot=128,
                            n_expts_act=4,
                            expt_data=None,
                            n_blocks=lambda m, bm: (
                                m
                                if m <= 128
                                else triton.cdiv(max(m - 128 + 1, 0), bm) + 127
                            ),
                        )
                        namespace["moe_gemm_a8w4"](
                            x,
                            weights,
                            None,
                            scales,
                            scale,
                            scale,
                            None,
                            rd,
                            swizzle_mx_scale="GFX1250_SCALE",
                            out_dtype=x.dtype,
                            apply_swiglu=True,
                            alpha=1.702,
                            limit=7.0,
                            preshuffled=True,
                            backend="gluon",
                            zero_padded_N=2880 if zero else None,
                            zero_padded_K=2880 if declared else None,
                        )
                        row = records[-1]
                        expected = (
                            args.expect_primary if batch == 168 and declared else 0
                        )
                        assert row["WEIGHT_K_LIMIT"] == expected, row
                        assert not row["DIRECT_WEIGHT_BUFFER"]
                        assert (
                            row["stride_w_e"],
                            row["stride_w_n"],
                            row["stride_w_k"],
                        ) == (4718592, 24576, 1)
                        assert weights.stride() == (4718592, 1, 24576)
                        if batch == 168:
                            assert (
                                row["BLOCK_M"],
                                row["BLOCK_N"],
                                row["BLOCK_K"],
                                row["NUM_BUFFERS"],
                                row["num_warps"],
                                row["ROW_TILE_FACTOR"],
                            ) == (32, 128, 128, 3, 4, 2)
                            assert row["ZERO_PAD_N"] == zero and row["grid_n"] == (
                                23 if zero else 24
                            )
                        row.update(
                            batch=batch,
                            declared=declared,
                            sparse_wmma=wmma,
                            sparse_epilogue=epilogue,
                            zero_tail=zero,
                        )
    if args.check_fc2:
        down_weights = torch.empty_strided(
            (128, 12288, 180), (2359296, 1, 12288), dtype=torch.uint8, device="meta"
        )
        down_scales = torch.empty((128, 384, 90), dtype=torch.uint8, device="meta")
        for batch in (8, 44, 168):
            for declared in (False, True):
                for explicit in (
                    (False, True) if args.direct_weight_buffer_fc2 else (False,)
                ):
                    namespace["_GPT_OSS_FC2_DIRECT_WEIGHT_BUFFER"] = explicit
                    x = torch.empty(
                        (batch * 4, 1536), dtype=torch.float8_e4m3fn, device="meta"
                    )
                    rd = NS(
                        block_m=16,
                        n_expts_tot=128,
                        n_expts_act=4,
                        expt_data=None,
                        n_blocks=lambda m, bm: (
                            m
                            if m <= 128
                            else triton.cdiv(max(m - 128 + 1, 0), bm) + 127
                        ),
                    )
                    namespace["moe_gemm_a8w4"](
                        x,
                        down_weights,
                        None,
                        down_scales,
                        scale,
                        None,
                        None,
                        rd,
                        swizzle_mx_scale="GFX1250_SCALE",
                        out_dtype=torch.bfloat16,
                        preshuffled=True,
                        backend="gluon",
                        zero_padded_K=1440 if declared else None,
                    )
                    row = records[-1]
                    assert row["WEIGHT_K_LIMIT"] == (
                        1440 if batch == 168 and declared else 0
                    ), row
                    assert (
                        row["stride_w_e"],
                        row["stride_w_n"],
                        row["stride_w_k"],
                    ) == (
                        2359296,
                        12288,
                        1,
                    )
                    assert not row["ZERO_PAD_N"] and row["ROW_TILE_FACTOR"] == 1
                    assert (
                        row["BLOCK_M"],
                        row["BLOCK_N"],
                        row["BLOCK_K"],
                        row["NUM_BUFFERS"],
                        row["num_warps"],
                    ) == (16, 256, 256, 2, 4)
                    assert row["DIRECT_WEIGHT_BUFFER"] == (
                        explicit and batch == 168 and declared
                    ), row
                    row.update(batch=batch, declared=declared, role="fc2")
    general_pairs = 0
    if args.check_general:
        assert args.direct_weight_buffer_fc2 and args.check_fc2
        for general in (False, True):
            namespace["_MOE_GENERAL_FC1"] = general
            namespace["_MOE_GENERAL_FC2"] = general
            for physical_k, live_k in ((1536, 1440), (2944, 2880)):
                dw = torch.empty_strided(
                    (128, physical_k * 8, 180),
                    (physical_k * 3072 // 2, 1, physical_k * 8),
                    dtype=torch.uint8,
                    device="meta",
                )
                ds = torch.empty(
                    (128, physical_k // 4, 90),
                    dtype=torch.uint8,
                    device="meta",
                )
                for rows in (12, 32, 176, 352, 672, 676):
                    for declared in (False, True):
                        pair = []
                        rd = NS(
                            block_m=16,
                            n_expts_tot=128,
                            n_expts_act=4,
                            expt_data=None,
                            n_blocks=lambda m, bm: (
                                m if m <= 128 else triton.cdiv(m - 127, bm) + 127
                            ),
                        )
                        for flag in (False, True):
                            namespace["_GPT_OSS_FC2_DIRECT_WEIGHT_BUFFER"] = flag
                            x = torch.empty(
                                (rows, physical_k),
                                dtype=torch.float8_e4m3fn,
                                device="meta",
                            )
                            namespace["moe_gemm_a8w4"](
                                x,
                                dw,
                                None,
                                ds,
                                scale,
                                None,
                                None,
                                rd,
                                swizzle_mx_scale="GFX1250_SCALE",
                                out_dtype=torch.bfloat16,
                                preshuffled=True,
                                backend="gluon",
                                zero_padded_K=live_k if declared else None,
                            )
                            row = records[-1]
                            assert row["DIRECT_WEIGHT_BUFFER"] == (
                                flag and declared and rows == 672 and physical_k == 1536
                            ), row
                            expect_limit = (
                                live_k
                                if declared
                                and (
                                    (
                                        general
                                        and rows <= 672
                                        and (physical_k == 1536 or rows > 256)
                                    )
                                    or (rows == 672 and physical_k == 1536)
                                )
                                else 0
                            )
                            assert row["WEIGHT_K_LIMIT"] == expect_limit, row
                            pair.append(
                                {
                                    k: v
                                    for k, v in row.items()
                                    if k != "DIRECT_WEIGHT_BUFFER"
                                }
                            )
                        assert pair[0] == pair[1], pair
                        general_pairs += 1
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        pin=args.pin or "working-tree",
        expected_primary=args.expect_primary,
        cases=len(records),
        candidate_launches=sum(r["WEIGHT_K_LIMIT"] == 2880 for r in records),
        retained_fc2_launches=sum(r["WEIGHT_K_LIMIT"] == 1440 for r in records),
        direct_fc2_launches=sum(r["DIRECT_WEIGHT_BUFFER"] for r in records),
        general_parent_launch_pairs=general_pairs,
        input_weight_stride=list(weights.stride()),
        records=records,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))


if __name__ == "__main__":
    main()
