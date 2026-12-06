# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Exact source quantization, ordinary FP8 copy, tails and changed-input graphs."""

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


def poison(tensors):
    for tensor in tensors:
        temporary = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        temporary.view(torch.uint8).fill_(0xA5)
        tensor.copy_(temporary)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale_value", [0.0073, 0.03125])
@pytest.mark.parametrize(
    "pattern", ["random", "uniform", "tied", "skewed", "concentrated"]
)
def test_source_quant_and_fp8_copy_exact(dtype, scale_value, pattern):
    assert get_arch() == "gfx1250"
    front = importlib.import_module(
        "sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe"
    )
    gen = torch.Generator(device="cuda").manual_seed(12057)
    hidden = torch.randn(
        (168, 2880), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    hidden[0, 0] = -0.0
    logits = make_logits(168, pattern, dtype)
    scale = torch.tensor(scale_value, dtype=torch.float32, device="cuda")
    output = torch.empty((168, 2944), dtype=torch.float8_e4m3fn, device="cuda")
    identity = torch.arange(168, device="cuda", dtype=torch.int32) * 4
    gather = torch.randperm(672, device="cuda", generator=gen).to(torch.int32)

    def reference():
        route = topk(logits, 4)
        quant = front._gather_pad_static_fp8(hidden, identity, 4, scale, 2944)
        gathered = front._gather_pad_static_fp8(hidden, gather, 4, scale, 2944)
        return (*stages(route), quant, gathered)

    def candidate():
        route = topk(logits, 4, source_quant=(hidden, scale, output))
        gathered = front._gather_pad_static_fp8(
            output, gather, 4, scale, 2944, prequantized=True
        )
        return (*stages(route), output, gathered)

    for a, b in zip(candidate(), reference(), strict=True):
        exact(a, b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = candidate()
    hidden.mul_(0.5)
    logits.copy_(make_logits(168, "skewed" if pattern == "random" else "random", dtype))
    scale.fill_(0.0137)
    gather.copy_(torch.randperm(672, device="cuda", generator=gen).to(torch.int32))
    expected = reference()
    poison(captured)
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(captured, expected, strict=True):
        exact(a, b)
    assert torch.count_nonzero(output[:, 2880:].view(torch.uint8)).item() == 0
    graph.reset()


@pytest.mark.parametrize("index_dtype", [torch.uint16, torch.int32])
@pytest.mark.parametrize("columns", [2880, 2944])
@pytest.mark.parametrize("scale_value", [1.0, float("nan")])
def test_fp8_copy_all_byte_encodings(index_dtype, columns, scale_value):
    front = importlib.import_module(
        "sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe"
    )
    byte_source = (
        torch.arange(168 * columns, device="cuda", dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .view(168, columns)
    )
    source = byte_source.view(torch.float8_e4m3fn)
    gather = torch.arange(671, -1, -1, device="cuda", dtype=torch.int32).to(index_dtype)
    scale = torch.tensor(scale_value, dtype=torch.float32, device="cuda")

    def candidate():
        return front._gather_pad_static_fp8(
            source, gather, 4, scale, 2944, prequantized=True
        )

    def reference():
        return torch.nn.functional.pad(
            byte_source[gather.to(torch.int64) // 4], (0, 2944 - columns)
        )

    exact(candidate().view(torch.uint8), reference())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = candidate()
    byte_source.bitwise_xor_(0x5A)
    poison((output,))
    graph.replay()
    torch.cuda.synchronize()
    exact(output.view(torch.uint8), reference())
    graph.reset()
