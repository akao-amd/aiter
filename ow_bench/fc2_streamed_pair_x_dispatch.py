# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Execute the actual B14 config getter and public wrapper with meta tensors."""

import ast
from functools import partial
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import triton

from ow_bench.sparse_fc1_buffers_config import select_config


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "aiter/ops/triton/moe/moe_op_gemm_a8w4.py"
KERNEL = ROOT / "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py"


def actual_wrapper(*, source=None, kernel_source=None, allow_launch_sequence=False):
    source = WRAPPER.read_text() if source is None else source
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
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    assert {n.name for n in functions} == wanted
    kernel = next(
        n
        for n in ast.parse(
            KERNEL.read_text() if kernel_source is None else kernel_source
        ).body
        if isinstance(n, ast.FunctionDef) and n.name == "_moe_gemm_a8w4_decode"
    )
    names = [n.arg for n in kernel.args.args]
    defaults = dict(
        zip(
            names[-len(kernel.args.defaults) :],
            [ast.literal_eval(n) for n in kernel.args.defaults],
        )
    )
    observed = []

    class Launch:
        def __getitem__(self, grid):
            def capture(*pos, **kw):
                row = defaults | dict(zip(names, pos)) | kw
                assert grid == (row["grid_m"] * row["grid_n"],)
                observed.append(row)

            return capture

    config = json.loads(
        (
            ROOT / "aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4/DEFAULT.json"
        ).read_text()
    )
    ns = dict(
        torch=torch,
        triton=triton,
        RoutingData=NS,
        EpCombineScatter=NS,
        get_arch=lambda: "gfx1250",
        get_moe_dispatch=lambda *args: config,
        _FC1_WEIGHT_N_BOUND=True,
        _FC2_STREAMED_PAIR_X=False,
        _FC2_SEPARATE_N_TAIL=False,
        _GPT_OSS_FC1_EPILOGUE_ROW8=True,
        _32K_MOE_UP_ROW_TILES=True,
        _GPT_OSS_SPARSE_FC1_WMMA=True,
        _GPT_OSS_SPARSE_FC1_EPILOGUE=True,
        _MOE_GENERAL_FC1=True,
        _MOE_GENERAL_FC2=True,
        _MOE_GENERAL_FC1_SHAPES={(3072, 2944): 2880, (5888, 2944): 5760},
        _MOE_GENERAL_FC2_SHAPES={(2880, 1536): 1440, (2880, 2944): 2880},
        _MOE_GENERAL_MAX_M=672,
        _moe_gemm_a8w4_decode_gluon=Launch(),
        reduce_grouped=lambda y, *args, **kw: y.squeeze(0),
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(WRAPPER), "exec"), ns)
    original_getter = ns["get_kernel_config_gluon"]

    def call(
        batch=168,
        buffers=3,
        fc1=True,
        paired=True,
        general=True,
        out_quant=False,
        weight_n_bound=True,
        row8=True,
        streamed_pair=False,
        metadata=True,
        metadata_override=None,
        declared_n="default",
        n_override=None,
        k_override=None,
        options=None,
        flags=None,
        config_override=None,
    ):
        selected_getter = partial(select_config, original_getter, buffers)
        ns["get_kernel_config_gluon"] = (
            selected_getter
            if config_override is None
            else lambda *args: config_override(selected_getter(*args))
        )
        ns["_FC2_STREAMED_PAIR_X"] = streamed_pair
        ns["_FC1_WEIGHT_N_BOUND"] = weight_n_bound
        ns["_GPT_OSS_FC1_EPILOGUE_ROW8"] = row8
        ns["_32K_MOE_UP_ROW_TILES"] = paired
        ns["_MOE_GENERAL_FC1"] = ns["_MOE_GENERAL_FC2"] = general
        if flags:
            ns.update(flags)
        k, n = (2944, 3072) if fc1 else (1536, 2880)
        k = k if k_override is None else k_override
        n = n if n_override is None else n_override
        rows = batch * 4
        rd = NS(
            block_m=16,
            n_expts_tot=128,
            n_expts_act=4,
            expt_data=(
                NS(
                    hist=torch.empty(128, dtype=torch.int32, device="meta"),
                    token_offs_raw=torch.empty(129, dtype=torch.int32, device="meta"),
                    token_offs_pad=torch.empty(129, dtype=torch.int32, device="meta"),
                    block_pid_map=torch.empty(162, dtype=torch.int32, device="meta"),
                )
                if metadata
                else None
            ),
            n_blocks=lambda m, bm: (
                m if m <= 128 else triton.cdiv(max(m - 127, 0), bm) + 127
            ),
        )
        if metadata_override is not None:
            for name, value in metadata_override.items():
                setattr(rd.expt_data, name, value)
        x = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device="meta")
        weight_k, scale_k = k // 2 * 16, k // 32 * 16
        weight = torch.empty_strided(
            (128, weight_k, n // 16),
            (weight_k * (n // 16), 1, weight_k),
            dtype=torch.uint8,
            device="meta",
        )
        scales = torch.empty_strided(
            (128, scale_k, n // 16),
            (scale_k * (n // 16), 1, scale_k),
            dtype=torch.uint8,
            device="meta",
        )
        scalar = torch.empty((), dtype=torch.float32, device="meta")
        bias = torch.empty((128, n), dtype=torch.float32, device="meta")
        before = len(observed)
        kwargs = dict(
            swizzle_mx_scale="GFX1250_SCALE",
            out_dtype=x.dtype if fc1 else torch.bfloat16,
            apply_swiglu=fc1,
            preshuffled=True,
            backend="gluon",
            zero_padded_N=(
                (2880 if fc1 else None) if declared_n == "default" else declared_n
            ),
            zero_padded_K=None if fc1 else 1440,
            out_mx_quant=out_quant,
        )
        if options:
            kwargs.update(options)
        ns["moe_gemm_a8w4"](
            x,
            weight,
            None,
            scales,
            kwargs.pop("x_static_scale", scalar),
            kwargs.pop("quant_static_scale", scalar if fc1 else None),
            kwargs.pop("bias", bias),
            rd,
            **kwargs,
        )
        if allow_launch_sequence:
            assert len(observed) - before in (1, 2)
            return observed[before:]
        assert len(observed) == before + 1
        return observed[-1]

    return call, ns, config, source


def scalar_signature(row):
    return {
        k: v for k, v in row.items() if type(v) in (int, float, bool, str, type(None))
    }


def source_hashes():
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (WRAPPER, KERNEL)
    }
