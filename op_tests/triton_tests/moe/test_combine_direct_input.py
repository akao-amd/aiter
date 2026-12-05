# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Exact primary grouped combine, poisoned/changed graph and fallback gates."""

import importlib
from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def implementation():
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    assert torch.cuda.is_available() and get_arch() == "gfx1250"
    return importlib.import_module("aiter.ops.triton.moe.reduce")


def exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert bool(torch.isfinite(actual.float()).all())
    assert bool(torch.isfinite(expected.float()).all())
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def reference(x, index, residual, dtype):
    acc = torch.zeros(
        (index.shape[0], x.shape[-1]), dtype=torch.float32, device=x.device
    )
    for gate in range(index.shape[1]):
        for part in range(x.shape[0]):
            acc += x[part, index[:, gate].long(), :].float()
    if residual is not None:
        acc += residual.float()
    return acc.to(dtype)


def call(mod, x, index, out, residual, enabled, expected, valid=None):
    original = mod._reduce_grouped_gluon
    records = []

    class Audit:
        def __getitem__(self, grid):
            launch = original[grid]

            def checked(*pos, **kw):
                assert kw["DIRECT_X_BUFFER"] is expected
                assert kw["NUM_WARPS"] == kw["num_warps"] == 8
                records.append(kw)
                return launch(*pos, **kw)

            return checked

    with patch.object(mod, "_GPT_OSS_COMBINE_DIRECT_INPUT", enabled), patch.object(
        mod, "_reduce_grouped_gluon", Audit()
    ):
        result = mod.reduce_grouped(x, index, out, residual=residual, indx_valid=valid)
    assert result is out
    return records


@pytest.mark.parametrize("seed", (51, 52))
@pytest.mark.parametrize("pattern", ("random", "reverse", "repeated", "edges"))
@pytest.mark.parametrize("index_dtype", (torch.uint16, torch.int32))
@pytest.mark.parametrize("residual", (False, True))
@pytest.mark.parametrize("strided", (False, True))
def test_primary_exact(implementation, seed, pattern, index_dtype, residual, strided):
    mod = implementation
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(
        (1, 672, 2880), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    index = torch.arange(672, device="cuda")
    if pattern == "random":
        index = index[torch.randperm(672, device="cuda", generator=generator)]
    elif pattern == "reverse":
        index = index.flip(0)
    elif pattern == "repeated":
        index = index % 4
    elif pattern == "edges":
        index = torch.where(index % 2 == 0, 0, 671)
    index = index.view(168, 4).to(index_dtype)
    res_backing = torch.randn(
        (168, 2912), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    res = res_backing[:, :2880] if residual else None
    backing = torch.full(
        (168, 2912 if strided else 2880),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    candidate = backing[:, :2880]
    stock = torch.empty_like(candidate)
    assert call(mod, x, index, stock, res, False, False)
    assert call(mod, x, index, candidate, res, True, True)
    exact(candidate, stock)
    exact(candidate, reference(x, index, res, torch.bfloat16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert call(mod, x, index, candidate, res, True, True)
    for changed in (False, True):
        if changed:
            x.mul_(0.5)
            index.copy_((671 - index.long()).to(index_dtype))
            if res is not None:
                res.mul_(0.25)
        assert call(mod, x, index, stock, res, False, False)
        backing.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        exact(candidate, stock)
        exact(candidate, reference(x, index, res, torch.bfloat16))
        if strided:
            assert bool(torch.isnan(backing[:, 2880:]).all())
    graph.reset()


@pytest.mark.parametrize(
    "case",
    (
        "small-M",
        "small-N",
        "split-K",
        "top2",
        "small-groups",
        "fp16",
        "fp32-input",
        "fp16-output",
        "noncontiguous-input",
        "gate-valid",
    ),
)
def test_fallback_exact(implementation, case):
    mod = implementation
    rows, groups, width, splits, topk = 672, 168, 2880, 1, 4
    xdtype = odtype = torch.bfloat16
    if case == "small-M":
        rows, groups = 176, 44
    elif case == "small-N":
        width = 2048
    elif case == "split-K":
        splits = 2
    elif case == "top2":
        topk = 2
    elif case == "small-groups":
        groups = 44
    elif case == "fp16":
        xdtype = odtype = torch.float16
    elif case == "fp32-input":
        xdtype = torch.float32
    elif case == "fp16-output":
        odtype = torch.float16
    generator = torch.Generator(device="cuda").manual_seed(53)
    gap = 32 if case == "noncontiguous-input" else 0
    x = torch.randn(
        (splits, rows, width + gap), dtype=xdtype, device="cuda", generator=generator
    )[..., :width]
    index = torch.randint(
        0, rows, (groups, topk), dtype=torch.int32, device="cuda", generator=generator
    )
    valid = torch.ones_like(index, dtype=torch.bool) if case == "gate-valid" else None
    stock = torch.empty((groups, width), dtype=odtype, device="cuda")
    candidate = torch.empty_like(stock)
    expected_launch = case not in ("noncontiguous-input", "gate-valid")
    assert (
        bool(call(mod, x, index, stock, None, False, False, valid)) == expected_launch
    )
    assert (
        bool(call(mod, x, index, candidate, None, True, False, valid))
        == expected_launch
    )
    exact(candidate, stock)
    exact(candidate, reference(x, index, None, odtype))
