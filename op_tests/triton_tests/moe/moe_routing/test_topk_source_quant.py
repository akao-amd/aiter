# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Exact top-k/source FP8 quantization and changed-input graph checks."""

import importlib

import pytest
import torch

from aiter.ops.triton.moe.moe_routing.topk import topk
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.moe_routing.test_routing_decode import make_logits


def exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def stages(result):
    values, indices, bits = result
    return values, indices, bits.data, bits.scratchpad, bits.scratchpad_partials


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale_value", [0.0073, 0.03125])
@pytest.mark.parametrize(
    "pattern", ["random", "uniform", "tied", "skewed", "concentrated"]
)
def test_topk_source_quant_exact(dtype, scale_value, pattern):
    assert get_arch() == "gfx1250", "This source-quant contract requires gfx1250"
    front = importlib.import_module(
        "sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe"
    )
    gen = torch.Generator(device="cuda").manual_seed(12054)
    hidden = torch.randn(
        (168, 2880), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    hidden[0, 0] = -0.0
    logits = make_logits(168, pattern, dtype)
    scale = torch.tensor(scale_value, dtype=torch.float32, device="cuda")
    output = torch.empty((168, 2944), dtype=torch.float8_e4m3fn, device="cuda")

    def reference():
        route = topk(logits, 4)
        quant = front._gather_pad_static_fp8(hidden, None, 4, scale, 2944)
        return (*stages(route), quant)

    def candidate():
        route = topk(logits, 4, source_quant=(hidden, scale, output))
        return (*stages(route), output)

    expected, actual = reference(), candidate()
    for a, b in zip(actual, expected):
        exact(a, b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = candidate()
    hidden.mul_(0.5)
    logits.copy_(make_logits(168, "skewed" if pattern == "random" else "random", dtype))
    scale.fill_(0.0137)
    expected = reference()
    for value in captured:
        if value.dtype.is_floating_point:
            value.view(torch.uint8).fill_(0x7F)
        else:
            value.fill_(0xFFFFFFFF if value.dtype == torch.uint32 else -1)
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(captured, expected):
        exact(a, b)
    assert torch.count_nonzero(output[:, 2880:].view(torch.uint8)).item() == 0
    graph.reset()
