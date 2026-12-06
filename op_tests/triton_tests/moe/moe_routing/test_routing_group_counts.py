# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Exact public grouped top-k/count/sort and poisoned live replay gates."""

import importlib

import pytest
import torch

from aiter.ops.triton.moe.moe_routing.topk import topk
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.moe_routing.test_routing_decode import (
    make_logits,
    tensors,
)
from ow_bench.routing_group_counts_reference import exact, expected_counts, poison


@pytest.fixture(autouse=True, params=[False, True])
def bitmap_method(request, monkeypatch):
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    monkeypatch.setattr(mod, "_BITMAP_GROUP_COUNTS", request.param)
    return request.param


@pytest.fixture(autouse=True, params=[False, True])
def grouped_reductions(request, monkeypatch):
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    monkeypatch.setattr(mod, "_GROUPED_TOP4_REDUCTIONS", request.param)
    return request.param


def stages(result):
    values, ids, bitmap = result
    return values, ids, bitmap.data, bitmap.scratchpad, bitmap.scratchpad_partials


@pytest.mark.parametrize("group", [8, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("stride", [128, 256])
@pytest.mark.parametrize(
    "pattern", ["random", "uniform", "tied", "skewed", "concentrated"]
)
def test_group_counts_exact(
    monkeypatch, bitmap_method, grouped_reductions, group, dtype, stride, pattern
):
    assert get_arch() == "gfx1250"
    top_module = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    kernel = top_module._topk
    witnessed = []
    reduction_witnesses = []

    class Witness:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kw):
                expected_method = bitmap_method and bool(kw.get("GROUP_ROWS", 0))
                assert kw.get("BITMAP_GROUP_COUNTS", False) is expected_method
                if not expected_method:
                    assert "BITMAP_GROUP_COUNTS" not in kw
                expected_reductions = (
                    grouped_reductions
                    and expected_method
                    and kw.get("GROUP_ROWS", 0) == 8
                )
                assert kw.get("GROUPED_TOP4_REDUCTIONS", False) is expected_reductions
                if not expected_reductions:
                    assert "GROUPED_TOP4_REDUCTIONS" not in kw
                reduction_witnesses.append(expected_reductions)
                witnessed.append(expected_method)
                return launch(*pos, **kw)

            return checked

    monkeypatch.setattr(top_module, "_topk", Witness())
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(route, "is_tdm_avail", lambda: False)
    monkeypatch.setattr(route, "_GPT_OSS_FUSED_ROUTING", True)
    monkeypatch.setattr(route, "_USE_HERD", False)
    logits = torch.empty_strided((168, 128), (stride, 1), dtype=dtype, device="cuda")
    logits.copy_(make_logits(168, pattern, dtype))
    words = 16 if group == 8 else 32
    # A storage offset checks neighboring bytes without admitting aliased inputs.
    backing = torch.full(
        ((168 + group - 1) // group * words + 2,),
        0xCDCDCDCD,
        dtype=torch.uint32,
        device="cuda",
    )
    counts = backing[1:-1].view((168 + group - 1) // group, words)

    def stock():
        top_result = topk(logits, 4)
        sorted_result = route.sort_tokens_decode(*top_result, 16)
        return (*stages(top_result), *sorted_result)

    def candidate():
        top_result = topk(logits, 4, group_counts=(counts, group))
        sorted_result = route.sort_tokens_decode(
            *top_result, 16, group_counts=(counts, group)
        )
        return (*stages(top_result), *sorted_result)

    expected, actual = stock(), candidate()
    assert len(expected) == len(actual) == 12
    for a, b in zip(actual, expected, strict=True):
        exact(a, b)
    exact(counts, expected_counts(expected[1], group))
    for a, b in zip(
        tensors(route.routing(logits, 4, group_count_rows=group)),
        tensors(route.routing(logits, 4)),
        strict=True,
    ):
        exact(a, b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = candidate()
    for changed in (False, True):
        if changed:
            logits.copy_(
                make_logits(
                    168,
                    "concentrated" if pattern != "concentrated" else "random",
                    dtype,
                )
            )
        expected = stock()
        poison((*captured, counts))
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(captured, expected, strict=True):
            exact(a, b)
        exact(counts, expected_counts(expected[1], group))
        assert backing[0].item() == backing[-1].item() == 0xCDCDCDCD
    graph.reset()
    assert len(witnessed) > 0
    if bitmap_method:
        assert any(witnessed) and not all(witnessed)
    else:
        assert not any(witnessed)
    if grouped_reductions and bitmap_method and group == 8:
        assert any(reduction_witnesses) and not all(reduction_witnesses)
    else:
        assert not any(reduction_witnesses)


@pytest.mark.parametrize("rows", [257, 512])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pattern", ["random", "tied"])
def test_grouped_reductions_generic_rows_unchanged(monkeypatch, rows, dtype, pattern):
    assert get_arch() == "gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    logits = make_logits(rows, pattern, dtype)
    with monkeypatch.context() as stock_flags:
        stock_flags.setattr(mod, "_GROUPED_TOP4_REDUCTIONS", False)
        expected = stages(topk(logits, 4))
    kernel = mod._topk
    launches = []

    class Witness:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kw):
                assert kw["BLOCK_M"] == 32
                assert "GROUPED_TOP4_REDUCTIONS" not in kw
                assert "BITMAP_GROUP_COUNTS" not in kw
                launches.append(kw)
                return launch(*pos, **kw)

            return checked

    monkeypatch.setattr(mod, "_topk", Witness())
    actual = stages(topk(logits, 4))
    for a, b in zip(actual, expected, strict=True):
        exact(a, b)
    assert len(launches) == 1


@pytest.mark.parametrize(
    "defect",
    [
        "group",
        "float_group",
        "batch44",
        "batch256",
        "experts",
        "topk",
        "dtype",
        "column_stride",
        "softmax",
        "score",
        "renorm",
        "scale",
        "pop",
        "shape",
        "strided",
        "alias",
    ],
)
def test_group_counts_reject_topk(monkeypatch, defect):
    assert get_arch() == "gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    logits = torch.empty((168, 128), dtype=torch.float32, device="cuda")
    counts = torch.empty((21, 16), dtype=torch.uint32, device="cuda")
    group, k, kwargs = 8, 4, {}
    if defect == "group":
        group = 4
    elif defect == "float_group":
        group = 8.0
    elif defect.startswith("batch"):
        logits = torch.empty((int(defect[5:]), 128), dtype=logits.dtype, device="cuda")
    elif defect == "experts":
        logits = torch.empty((168, 256), dtype=logits.dtype, device="cuda")
    elif defect == "topk":
        k = 6
    elif defect == "dtype":
        logits = logits.half()
    elif defect == "column_stride":
        logits = torch.empty((168, 256), dtype=logits.dtype, device="cuda")[:, ::2]
    elif defect == "softmax":
        kwargs["apply_softmax"] = False
    elif defect == "score":
        kwargs.update(score_mode="sigmoid", apply_softmax=False)
    elif defect == "renorm":
        kwargs["renorm"] = True
    elif defect == "scale":
        kwargs["routed_scaling_factor"] = 2.0
    elif defect == "pop":
        kwargs["pop_out"] = torch.empty((128,), dtype=torch.int32, device="cuda")
    elif defect == "shape":
        counts = counts[:, :8]
    elif defect == "strided":
        counts = torch.empty((21, 32), dtype=counts.dtype, device="cuda")[:, ::2]
    elif defect == "alias":
        counts = logits.view(torch.uint32).flatten()[:336].view(21, 16)

    class NoLaunch:
        def __getitem__(self, grid):
            raise RuntimeError("Unsupported inputs reached kernel launch")

    monkeypatch.setattr(mod, "_topk", NoLaunch())
    with pytest.raises(AssertionError):
        topk(logits, k, group_counts=(counts, group), **kwargs)


@pytest.mark.parametrize(
    "defect",
    ["group", "float_group", "batch", "dtype", "shape", "strided", "alias", "arch"],
)
def test_group_counts_reject_sort(monkeypatch, defect):
    assert get_arch() == "gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    logits = make_logits(44 if defect == "batch" else 168, "random")
    vals, ids, bitmap = topk(logits, 4)
    counts = torch.empty((21, 16), dtype=torch.uint32, device="cuda")
    group = 8
    if defect == "group":
        group = 4
    elif defect == "float_group":
        group = 8.0
    elif defect == "dtype":
        counts = counts.to(torch.int32)
    elif defect == "shape":
        counts = counts[:, :8]
    elif defect == "strided":
        counts = torch.empty((21, 32), dtype=counts.dtype, device="cuda")[:, ::2]
    elif defect == "alias":
        counts = vals.view(torch.uint32).flatten()[:336].view(21, 16)
    elif defect == "arch":
        monkeypatch.setattr(mod, "get_arch", lambda: "gfx950")
    with pytest.raises(AssertionError):
        mod.sort_tokens_decode(vals, ids, bitmap, 16, group_counts=(counts, group))
