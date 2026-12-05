#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BRIEF v1 + Amendment 1: run the actual frontend and audit closures on CPU.

Routing, quantization, weights and GEMM outputs are substitutes. The actual
frontend padding and declaration guards, plus collect/forward audits, run.
This is a dispatch check, not GPU or numerical evidence.
"""

import argparse
import ast
from copy import deepcopy
import json
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = "python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path)
    parser.add_argument("--expected-frontend-sha256")
    args = parser.parse_args()
    root = (
        args.sglang_root
        or Path(importlib.util.find_spec("sglang").origin).resolve().parents[2]
    )
    torch.set_num_threads(1)
    source = (root / FRONTEND).read_text()
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    if args.expected_frontend_sha256:
        assert source_hash == args.expected_frontend_sha256, (root, source_hash)
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "aiter_w4a8_gfx1250_forward"
    )
    assert "intermediate_size" in {arg.arg for arg in function.args.args}, root
    front = ModuleType("cpu_frontend")
    front.__dict__.update(
        torch=torch,
        _BACKEND="gluon",
        _KERNEL_GATHER=False,
        _FUSED_GATHER_QUANT=False,
        _ZERO_PAD_FC1=True,
        _ZERO_PAD_FC1_K=False,
        _ZERO_PAD_FC2_K=True,
        _ZERO_PAD_GENERAL=True,
    )
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(
                    body=[future]
                    + [
                        deepcopy(node)
                        for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef)
                        and node.name == "_zero_pad_shape_ok"
                    ]
                    + [deepcopy(function)],
                    type_ignores=[],
                )
            ),
            str(root / FRONTEND),
            "exec",
        ),
        front.__dict__,
    )
    harness = ast.parse(
        (
            Path(__file__).resolve().parent / "combine_direct_input_serving.py"
        ).read_text()
    )
    collect = next(
        node
        for node in ast.walk(harness)
        if isinstance(node, ast.FunctionDef) and node.name == "collect"
    )
    forward = next(
        node
        for node in ast.walk(harness)
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    calls, stages = [], []

    def routing(logits, topk, **kwargs):
        index = torch.arange(168 * 4, dtype=torch.int32, device="cpu")
        return NS(gate_scal=None), index, index

    def quantize(x, scale):
        return torch.zeros(x.shape, dtype=torch.float8_e4m3fn, device="cpu")

    def gather_quantize(x, index, topk, scale, width):
        return torch.zeros(
            (index.numel(), width), dtype=torch.float8_e4m3fn, device="cpu"
        )

    def original(x, *pos, **kwargs):
        calls.append(
            dict(
                role="fc1" if kwargs.get("apply_swiglu") else "fc2",
                input_shape=list(x.shape),
                module_combine_flag=ns["reduce_mod"]._GPT_OSS_COMBINE_DIRECT_INPUT,
                declaration=kwargs.get("zero_padded_K"),
                zero_tail=kwargs.get("zero_padded_N"),
            )
        )
        return (
            torch.zeros((672, 1536), dtype=torch.float8_e4m3fn, device="cpu")
            if kwargs.get("apply_swiglu")
            else torch.zeros((168, 2880), dtype=torch.bfloat16, device="cpu")
        )

    scale = torch.ones((), dtype=torch.float32, device="cpu")
    ns = dict(
        original=original,
        stages=stages,
        front=front,
        mod=NS(),
        state={},
        hidden=torch.zeros((168, 2880), dtype=torch.bfloat16, device="cpu"),
        router=torch.zeros((168, 128), dtype=torch.float32, device="cpu"),
        a13=scale,
        a2=scale,
        gemm_kwargs=dict(
            w13_weight=object(),
            w13_weight_scale=object(),
            w13_weight_bias=object(),
            w2_weight=object(),
            w2_weight_scale=object(),
            w2_weight_bias=object(),
            intermediate_size=1440,
            pad_hidden_to=2944,
            backend="gluon",
            preshuffled=True,
            swizzle_mx_scale="GFX1250_SCALE",
        ),
    )
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[deepcopy(collect), deepcopy(forward)], type_ignores=[])
            ),
            "actual_frontend_audit_closures",
            "exec",
        ),
        ns,
    )
    front._import_aiter_w4a8 = lambda: (NS(routing=routing), ns["collect"], quantize)
    front._gather_pad_static_fp8 = gather_quantize
    ns["reduce_mod"] = NS(
        _GPT_OSS_COMBINE_DIRECT_INPUT=False, _reduce_grouped_gluon=object()
    )
    records = []
    for fused in (False, True):
        front._FUSED_GATHER_QUANT = fused
        for enabled in (False, True):
            calls.clear()
            output = ns["forward"](enabled)
            assert len(output) == len(calls) == 2
            assert calls[0]["input_shape"] == [672, 2944]
            assert calls[1]["input_shape"] == [672, 1536]
            assert calls[0]["zero_tail"] == 2880 and calls[1]["declaration"] == 1440
            assert calls[0]["declaration"] is None
            assert ns["reduce_mod"]._GPT_OSS_COMBINE_DIRECT_INPUT is enabled
            assert all(c["module_combine_flag"] is enabled for c in calls)
            records.append(dict(fused_gather=fused, enabled=enabled, status="pass"))
    outer = next(
        n for n in harness.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    outer = deepcopy(next(n for n in outer.body if isinstance(n, ast.With)))
    mod = ns["mod"]
    mod.__dict__.update(
        _32K_MOE_UP_ROW_TILES=False,
        _moe_gemm_a8w4_decode_gluon=object(),
        _GPT_OSS_SPARSE_FC1_WMMA=False,
        _GPT_OSS_SPARSE_FC1_EPILOGUE=False,
    )
    reduce_mod = ns["reduce_mod"]
    reduce_mod._GPT_OSS_COMBINE_DIRECT_INPUT = False
    front._ZERO_PAD_FC1 = front._ZERO_PAD_FC2_K = False
    before = (
        dict(mod.__dict__),
        dict(reduce_mod.__dict__),
        {
            k: getattr(front, k)
            for k in ("_ZERO_PAD_FC1", "_ZERO_PAD_FC2_K", "_import_aiter_w4a8")
        },
    )
    sentinel, combine_sentinel = object(), object()

    def inspect_context():
        assert mod._moe_gemm_a8w4_decode_gluon is sentinel
        assert reduce_mod._reduce_grouped_gluon is combine_sentinel
        assert (
            mod._32K_MOE_UP_ROW_TILES
            and mod._GPT_OSS_SPARSE_FC1_WMMA
            and mod._GPT_OSS_SPARSE_FC1_EPILOGUE
        )
        assert front._ZERO_PAD_FC1 and front._ZERO_PAD_FC2_K
        assert not reduce_mod._GPT_OSS_COMBINE_DIRECT_INPUT
        ns["forward"](True)
        assert reduce_mod._GPT_OSS_COMBINE_DIRECT_INPUT
        if forced_failure:
            raise RuntimeError("forced context failure")

    outer.body = ast.parse("inspect_context()").body
    ns.update(
        patch=patch,
        KernelAudit=lambda: sentinel,
        CombineAudit=lambda *a: combine_sentinel,
        inspect_context=inspect_context,
        routing_mod=NS(routing=routing),
        quant=quantize,
        combine_records=[],
    )
    code = compile(
        ast.fix_missing_locations(ast.Module(body=[outer], type_ignores=[])),
        "actual_combine_frontend_outer_context",
        "exec",
    )
    for forced_failure in (False, True):
        try:
            exec(code, ns)
        except RuntimeError as error:
            assert forced_failure and str(error) == "forced context failure"
        assert mod.__dict__ == before[0] and reduce_mod.__dict__ == before[1]
        assert {k: getattr(front, k) for k in before[2]} == before[2]
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=len(records),
        frontend_source_sha256=source_hash,
        frontend_root=str(root),
        normal_and_exception_outer_context_restoration=True,
        retained_B12_zero_padding_and_combine_flags_checked=True,
        caveat="Actual B12 frontend and collect/forward closures; CPU routing/quantization/GEMM substitutes, no numerical or GPU result.",
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
