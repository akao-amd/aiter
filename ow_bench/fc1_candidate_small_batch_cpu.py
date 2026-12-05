#!/usr/bin/env python3
"""BRIEF v1 + Amendment1: execute actual FC1 test audits on B12 meta launches.

The public wrapper, config lookup, views, allocations and unit audit run.
Device queries, routing metadata and device execution are substituted.
"""

import argparse
import ast
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FEATURES = {
    "FC1_WEIGHT_STREAM": "fc1_weight_stream",
    "FC1_STATIC_GRID": "fc1_static_grid",
    "FC1_STATIC_K": "fc1_static_k",
    "FC1_EPILOGUE_ROW8": "fc1_epilogue_row8",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature", choices=FEATURES, required=True)
    parser.add_argument("--previous-test-sha")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    slug = FEATURES[args.feature]
    dispatch = importlib.import_module(f"ow_bench.{slug}_dispatch_cpu")
    audit_flags = importlib.import_module("ow_bench.b8_audit").audit_flags
    test_path = f"op_tests/triton_tests/moe/test_moe_a8w4_{slug}.py"
    test_source = (
        subprocess.check_output(
            ["git", "show", f"{args.previous_test_sha}:{test_path}"],
            cwd=ROOT,
            text=True,
        )
        if args.previous_test_sha
        else (ROOT / test_path).read_text()
    )
    checked = next(
        n
        for n in ast.walk(ast.parse(test_source))
        if isinstance(n, ast.FunctionDef) and n.name == "checked"
    )
    kernel_node = next(
        n
        for n in ast.parse(dispatch.read(dispatch.KERNEL)).body
        if isinstance(n, ast.FunctionDef) and n.name == "_moe_gemm_a8w4_decode"
    )
    names = [n.arg for n in kernel_node.args.args]
    scalar = torch.empty((), dtype=torch.float32, device="meta")
    reduce_node = next(
        n
        for n in ast.parse((ROOT / "aiter/ops/triton/moe/reduce.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "validate_reduce_out"
    )
    scenarios = []
    accepted = reproduced = 0
    for rows in (32, 176, 672):
        for mode in ("normal", "no_zero_tail", "no_sparse_wmma"):
            for enabled in (False, True):
                records, old_records = [], []
                env = dispatch.build(dispatch.read(dispatch.WRAPPER), records)
                parent = dispatch.build(
                    dispatch.read(dispatch.WRAPPER, dispatch.PIN), old_records
                )
                state = dict(
                    expected=enabled,
                    declared=mode != "no_zero_tail",
                    sparse=mode != "no_sparse_wmma",
                    fc1=0,
                    fc2=0,
                    candidate=0,
                )
                for namespace in (env, parent):
                    exec(
                        compile(
                            ast.Module(body=[deepcopy(reduce_node)], type_ignores=[]),
                            "reduce.py",
                            "exec",
                        ),
                        namespace,
                    )
                    namespace["_GPT_OSS_SPARSE_FC1_WMMA"] = state["sparse"]
                    namespace["_GPT_OSS_" + args.feature] = enabled
                unit = dict(
                    kernel=NS(arg_names=names),
                    state=state,
                    audit_flags=audit_flags,
                    launch=lambda *p, **kw: None,
                )
                exec(
                    compile(
                        ast.Module(body=[deepcopy(checked)], type_ignores=[]),
                        test_path,
                        "exec",
                    ),
                    unit,
                )
                original = env["_moe_gemm_a8w4_decode_gluon"]

                class AuditKernel:
                    def __getitem__(self, grid):
                        unit["grid"] = grid
                        unit["launch"] = original[grid]
                        return unit["checked"]

                env["_moe_gemm_a8w4_decode_gluon"] = AuditKernel()
                rd = NS(
                    block_m=16,
                    n_expts_tot=128,
                    n_expts_act=4,
                    expt_data=None,
                    n_blocks=lambda m, bm: (
                        m if m <= 128 else (m - 127 + bm - 1) // bm + 127
                    ),
                )
                failed = False
                for stage, (role, n, k, padded_k) in enumerate(
                    (
                        (True, 3072, 2944, 3072),
                        (False, 2880, 1536, 1536),
                        (False, 2880, 1536, 1536),
                    )
                ):
                    x = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device="meta")
                    weight = torch.empty_strided(
                        (128, padded_k * 8, n // 16),
                        (3072 * padded_k // 2, 1, padded_k * 8),
                        dtype=torch.uint8,
                        device="meta",
                    )
                    scales = torch.empty(
                        (128, n // 4, padded_k // 32 * 4),
                        dtype=torch.uint8,
                        device="meta",
                    )
                    bias = torch.empty_strided(
                        (128, n), (3072, 1), dtype=torch.float32, device="meta"
                    )
                    kwargs = dict(
                        swizzle_mx_scale="GFX1250_SCALE",
                        out_dtype=x.dtype if role else torch.bfloat16,
                        apply_swiglu=role,
                        alpha=1.702,
                        limit=7.0,
                        preshuffled=True,
                        backend="gluon",
                    )
                    if not role:
                        kwargs["gammas"] = torch.empty(
                            rows, dtype=torch.float32, device="meta"
                        )
                    if stage == 2:
                        kwargs["scatter_indx"] = torch.empty(
                            rows, dtype=torch.uint16, device="meta"
                        )
                    kwargs["zero_padded_N" if role else "zero_padded_K"] = (
                        (2880 if state["declared"] else None) if role else 1440
                    )
                    parent["moe_gemm_a8w4"](
                        x,
                        weight,
                        None,
                        scales,
                        scalar,
                        scalar if role else None,
                        bias,
                        rd,
                        **kwargs,
                    )
                    try:
                        env["moe_gemm_a8w4"](
                            x,
                            weight,
                            None,
                            scales,
                            scalar,
                            scalar if role else None,
                            bias,
                            rd,
                            **kwargs,
                        )
                    except AssertionError:
                        if not args.previous_test_sha or rows != 32:
                            raise
                        reproduced += 1
                        failed = True
                        break
                    expected = dict(old_records[-1])
                    expected[args.feature] = bool(
                        role
                        and enabled
                        and state["declared"]
                        and state["sparse"]
                        and rows == 672
                    )
                    assert records[-1] == expected, (
                        rows,
                        mode,
                        enabled,
                        records[-1],
                        expected,
                    )
                    accepted += 1
                if not failed:
                    assert state["fc1"] == 1 and state["fc2"] == 2
                    assert bool(state["candidate"]) == bool(
                        enabled
                        and state["declared"]
                        and state["sparse"]
                        and rows == 672
                    )
                scenarios.append(
                    dict(
                        rows=rows,
                        mode=mode,
                        enabled=enabled,
                        reproduced_previous_failure=failed,
                        status="pass",
                    )
                )
    if args.previous_test_sha:
        assert reproduced == 6 and accepted == 36
    else:
        assert reproduced == 0 and accepted == 54
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        feature=args.feature,
        parent=dispatch.PIN,
        previous_test_sha=args.previous_test_sha,
        test_source_sha256=hashlib.sha256(test_source.encode()).hexdigest(),
        scenarios=scenarios,
        accepted_actual_unit_wrapper_launches=accepted,
        reproduced_previous_failures=reproduced,
        caveat=__doc__,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("scenarios", "caveat")}
        )
    )


if __name__ == "__main__":
    main()
