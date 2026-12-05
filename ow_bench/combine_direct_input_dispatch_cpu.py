# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Execute the complete public combine wrapper with meta tensors and launch stubs."""

import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "aiter/ops/triton/moe/reduce.py").read_text())
    fn = deepcopy(
        next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "reduce_grouped"
        )
    )
    namespace = dict(
        torch=torch,
        triton=NS(
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
            cdiv=lambda a, b: (a + b - 1) // b,
        ),
    )
    records = []

    class Kernel:
        def __init__(self, kind):
            self.kind = kind

        def __getitem__(self, grid):
            def launch(*pos, **kw):
                records.append(dict(kind=self.kind, grid=grid, kwargs=kw))

            return launch

    namespace.update(
        _reduce_grouped_gluon=Kernel("gluon"),
        _reduce_grouped=Kernel("triton"),
        _reduce_grouped_gluon_num_warps=lambda n: 8,
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
            "actual_public_reduce_grouped_wrapper",
            "exec",
        ),
        namespace,
    )
    cases = [dict(name="primary")]
    cases += [
        dict(name=name, **change)
        for name, change in (
            ("small-M", dict(rows=176, groups=44)),
            ("small-N", dict(width=2048)),
            ("split-K", dict(splits=2)),
            ("top2", dict(topk=2)),
            ("small-groups", dict(groups=44)),
            ("fp16", dict(xdtype=torch.float16, odtype=torch.float16)),
            ("fp32-input", dict(xdtype=torch.float32)),
            ("fp16-output", dict(odtype=torch.float16)),
            ("noncontiguous-input", dict(xgap=32, fallback=True)),
            ("gate-valid", dict(gate_valid=True, fallback=True)),
            ("noncontiguous-indices", dict(igap=1, fallback=True)),
            ("TDM-unavailable", dict(tdm=False, fallback=True)),
            ("swiglu", dict(swiglu=True, fallback=True)),
            ("column-reduction", dict(reduction_n=2, fallback=True)),
        )
    ]
    passed = enabled_launches = 0
    for enabled in (False, True):
        for spec in cases:
            for ogap, residual in ((0, False), (32, False), (32, True)):
                rows, groups = spec.get("rows", 672), spec.get("groups", 168)
                width, splits, topk = (
                    spec.get("width", 2880),
                    spec.get("splits", 1),
                    spec.get("topk", 4),
                )
                xgap, igap = spec.get("xgap", 0), spec.get("igap", 0)
                x = torch.empty(
                    (splits, rows, width + xgap),
                    device="meta",
                    dtype=spec.get("xdtype", torch.bfloat16),
                )[..., :width]
                index = torch.empty(
                    (groups, topk * (igap + 1)), device="meta", dtype=torch.uint16
                )[:, :: (igap + 1)]
                out = torch.empty(
                    (groups, width + ogap),
                    device="meta",
                    dtype=spec.get("odtype", torch.bfloat16),
                )[:, :width]
                res = torch.empty_like(out) if residual else None
                valid = (
                    torch.empty(index.shape, dtype=torch.bool, device="meta")
                    if spec.get("gate_valid")
                    else None
                )
                namespace["_GPT_OSS_COMBINE_DIRECT_INPUT"] = enabled
                namespace["is_tdm_avail"] = lambda: spec.get("tdm", True)
                records.clear()
                result = namespace["reduce_grouped"](
                    x,
                    index,
                    out,
                    apply_swiglu=spec.get("swiglu", False),
                    reduction_n=spec.get("reduction_n", 1),
                    residual=res,
                    indx_valid=valid,
                )
                assert result is out and len(records) == 1
                record = records[0]
                assert record["kind"] == (
                    "triton" if spec.get("fallback") else "gluon"
                ), spec
                if record["kind"] == "gluon":
                    expected = enabled and spec["name"] == "primary"
                    assert record["kwargs"]["DIRECT_X_BUFFER"] is expected, spec
                    assert record["kwargs"]["HAS_EXT_RESIDUAL"] is residual
                    assert record["grid"] == (groups,)
                    enabled_launches += int(expected)
                passed += 1
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        actual_wrapper_cases=passed,
        direct_primary_launches=enabled_launches,
        default_off_and_shape_dtype_arch_fallbacks_preserved=True,
        primary_strided_output_and_residual_supported=True,
        caveat="Actual wrapper with meta tensors and substituted launches; no numerical or GPU result.",
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
