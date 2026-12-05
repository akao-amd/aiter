# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Byte-exact routing and graph transitions for shared expert histograms."""

import importlib

import pytest
import torch

from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.moe_routing.test_routing_decode import (
    assert_exact,
    make_logits,
    tensors,
)
from ow_bench.routing_expert_groups_audit import RoutingAudit


def module(monkeypatch):
    if get_arch() != "gfx1250":
        pytest.skip("Grouped routing is opt-in for gfx1250.")
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(mod, "is_tdm_avail", lambda: False)
    monkeypatch.setattr(mod, "_USE_HERD", False)
    monkeypatch.setattr(mod, "_GPT_OSS_FUSED_ROUTING", True)
    return mod


def logits_for(pattern, dtype):
    if pattern not in ("empty_neighbor", "last_expert"):
        return make_logits(168, pattern, dtype)
    logits = make_logits(168, "random", dtype)
    ids = [1, 33, 65, 97] if pattern == "empty_neighbor" else [1, 3, 63, 127]
    logits[:, ids] += 100
    return logits


@pytest.mark.parametrize("group", [2, 4, 8])
@pytest.mark.parametrize(
    "pattern",
    [
        "random",
        "uniform",
        "tied",
        "skewed",
        "concentrated",
        "empty_neighbor",
        "last_expert",
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_routing_expert_groups_exact(monkeypatch, group, pattern, dtype):
    mod = module(monkeypatch)
    logits = logits_for(pattern, dtype)
    monkeypatch.setattr(mod, "_GPT_OSS_ROUTING_EXPERT_GROUPS", "1")
    expected = mod.routing(logits, 4, sm_first=False)
    reference = mod.routing_torch(logits, 4, sm_first=False)
    audit = RoutingAudit(mod._combined_routing_decode, group)
    monkeypatch.setattr(mod, "_combined_routing_decode", audit)
    monkeypatch.setattr(mod, "_GPT_OSS_ROUTING_EXPERT_GROUPS", str(group))
    assert_exact(mod.routing(logits, 4, sm_first=False), expected)
    for actual, ref in zip(tensors(expected)[1:8], tensors(reference)[1:8]):
        assert torch.equal(actual.to(torch.int32), ref.to(torch.int32))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = mod.routing(logits, 4, sm_first=False)
    assert audit.summary()["launches"] == 2
    # Change values in the same input allocation, including empty/live experts.
    for changed in ("concentrated", "random", "uniform"):
        logits.copy_(make_logits(168, changed, dtype))
        with monkeypatch.context() as context:
            context.setattr(mod, "_combined_routing_decode", audit.kernel)
            context.setattr(mod, "_GPT_OSS_ROUTING_EXPERT_GROUPS", "1")
            expected = mod.routing(logits, 4, sm_first=False)
        for tensor in tensors(replay):
            tensor.view(torch.uint8).fill_(0xA5)
        graph.replay()
        torch.cuda.synchronize()
        assert_exact(replay, expected)
    graph.reset()


@pytest.mark.parametrize("group", [2, 4, 8])
@pytest.mark.parametrize("batch", [17, 44, 167, 169, 256])
def test_routing_expert_groups_batch_fallback(monkeypatch, group, batch):
    mod = module(monkeypatch)
    logits = make_logits(batch, "random")
    monkeypatch.setattr(mod, "_GPT_OSS_ROUTING_EXPERT_GROUPS", "1")
    expected = mod.routing(logits, 4, sm_first=False)
    audit = RoutingAudit(mod._combined_routing_decode, 1, batch)
    monkeypatch.setattr(mod, "_combined_routing_decode", audit)
    monkeypatch.setattr(mod, "_GPT_OSS_ROUTING_EXPERT_GROUPS", str(group))
    assert_exact(mod.routing(logits, 4, sm_first=False), expected)
    assert audit.summary()["launches"] == 1


@pytest.mark.parametrize("group", [2, 4, 8])
@pytest.mark.parametrize(
    "experts,topk,sm_first", [(128, 6, False), (256, 4, False), (128, 4, True)]
)
def test_routing_expert_groups_model_fallback(
    monkeypatch, group, experts, topk, sm_first
):
    mod = module(monkeypatch)
    logits = torch.randn((168, experts), dtype=torch.float32, device="cuda")
    monkeypatch.setattr(mod, "_GPT_OSS_ROUTING_EXPERT_GROUPS", "1")
    expected = mod.routing(logits, topk, sm_first=sm_first)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unsupported model reached grouped sorter")

    monkeypatch.setattr(mod, "sort_tokens_decode", forbidden)
    monkeypatch.setattr(mod, "_GPT_OSS_ROUTING_EXPERT_GROUPS", str(group))
    assert_exact(mod.routing(logits, topk, sm_first=sm_first), expected)
