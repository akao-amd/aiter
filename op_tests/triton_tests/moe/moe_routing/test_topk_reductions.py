# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Exact packed-key top4 and live replay checks through the public wrapper."""

import importlib
import os
from unittest.mock import patch

import pytest
import torch

from aiter.ops.triton.utils._triton.arch_info import get_arch


@pytest.fixture
def top():
    if get_arch() != "gfx1250":
        pytest.skip("Packed top4 reduction screen requires gfx1250")
    return importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")


def check(actual, expected):
    assert actual[0].shape == expected[0].shape
    assert torch.equal(
        actual[0].contiguous().view(torch.uint8),
        expected[0].contiguous().view(torch.uint8),
    )
    assert torch.equal(actual[1], expected[1])
    for name in ("data", "scratchpad", "scratchpad_partials"):
        assert torch.equal(getattr(actual[2], name), getattr(expected[2], name))


def call(top, x, enabled, softmax=True):
    observed = []
    kernel = top._topk

    class Audit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kw):
                assert grid == (168,)
                assert kw["REPEATED_TOP4"] is enabled
                assert kw["num_warps"] == (1 if enabled else 8)
                observed.append(True)
                return launch(*pos, **kw)

            return checked

    with patch.dict(
        os.environ, {"AITER_GPT_OSS_TOPK_REDUCTIONS": str(int(enabled))}
    ), patch.object(top, "_topk", Audit()):
        result = top.topk(x, 4, apply_softmax=softmax)
    assert observed == [True]
    return result


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("stride", [128, 256])
@pytest.mark.parametrize("softmax", [False, True])
@pytest.mark.parametrize(
    "pattern", ["random", "tied", "large", "skewed", "concentrated"]
)
def test_exact(top, dtype, stride, softmax, pattern):
    x = torch.empty_strided((168, 128), (stride, 1), dtype=dtype, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(120556)
    x.copy_(torch.randn((168, 128), dtype=torch.float32, device="cuda", generator=gen))
    if pattern == "tied":
        x.zero_()
    elif pattern == "large":
        x.mul_(50)
    elif pattern == "skewed":
        x[:, :16] += 4
    elif pattern == "concentrated":
        x[:, :4] += 100
    expected = call(top, x, False, softmax)
    actual = call(top, x, True, softmax)
    check(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_raw_encodings(top, dtype):
    width = 32 if dtype == torch.float32 else 16
    full = (1 << width) - 1
    sign = 1 << (width - 1)
    for bank in range(4):
        raw = torch.arange(168 * 128, device="cuda").reshape(168, 128)
        if width == 16:
            raw = (raw + bank * 168 * 128) & full
            x = raw.to(torch.int16).view(torch.bfloat16)
        else:
            raw = (raw * 214013 + 2531011 + bank * 0x40000000) & full
            special = torch.tensor(
                [
                    0,
                    0x80000000,
                    0x7F800000,
                    0xFF800000,
                    0x7FC00000,
                    0xFFC00000,
                    0x7FFFFFFF,
                    0xFFFFFFFF,
                ],
                device="cuda",
            )
            raw[:, :8] = special
            x = raw.to(torch.int32).view(torch.float32)
        value_key = raw ^ torch.where((raw & sign) != 0, full, sign)
        keys = (value_key << 16) | torch.arange(128, device="cuda")[None, :]
        indices = torch.topk(keys, 4, dim=1).indices.sort(dim=1).values
        actual = call(top, x, True, False)
        expected = call(top, x, False, False)
        check(actual, expected)
        assert torch.equal(actual[1].long(), indices)
        selected = torch.gather(raw, 1, indices)
        observed = (
            actual[0].view(torch.int32 if width == 32 else torch.int16).long() & full
        )
        assert torch.equal(observed, selected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("stride", [128, 256])
def test_graph_mutations(top, dtype, stride):
    gen = torch.Generator(device="cuda").manual_seed(120557)
    x = torch.empty_strided((168, 128), (stride, 1), dtype=dtype, device="cuda")
    x.zero_()
    call(top, x, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = call(top, x, True)
    for pattern in ("tied", "random", "concentrated"):
        x.copy_(
            torch.randn((168, 128), dtype=torch.float32, device="cuda", generator=gen)
        )
        if pattern == "tied":
            x.zero_()
        elif pattern == "concentrated":
            x[:, :4] += 100
        expected = call(top, x, False)
        replay[0].view(torch.uint8).fill_(0xA5)
        replay[1].fill_(-1)
        for name in ("data", "scratchpad", "scratchpad_partials"):
            getattr(replay[2], name).fill_(0xFFFFFFFF if name == "data" else -1)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        check(replay, expected)
    graph.reset()
