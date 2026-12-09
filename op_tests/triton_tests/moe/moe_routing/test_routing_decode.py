# SPDX-License-Identifier: MIT
"""Stable decode routing checks, including concentrated multi-tile experts."""

import importlib

import pytest
import torch

from aiter.ops.triton.utils._triton.arch_info import get_arch


def make_logits(batch, pattern, dtype=torch.float32):
    gen = torch.Generator(device="cuda").manual_seed(1205 + batch)
    logits = torch.randn((batch, 128), dtype=dtype, device="cuda", generator=gen)
    if pattern == "tied":
        logits.zero_()
    elif pattern == "concentrated":
        logits[:, :4] += 100
    elif pattern == "skewed":
        logits[:, :16] += 4
    elif pattern == "uniform":
        ids = torch.arange(batch * 4, device="cuda").reshape(batch, 4) % 128
        logits.fill_(-100)
        logits.scatter_(1, ids, 1)
    else:
        assert pattern == "random"
    return logits


def tensors(result):
    rd, gather, scatter = result
    return (
        rd.gate_scal,
        rd.expt_hist,
        rd.expt_data.hist,
        rd.expt_data.token_offs_raw,
        rd.expt_data.token_offs_pad,
        rd.expt_data.block_pid_map,
        gather,
        scatter,
    )


@pytest.mark.parametrize("batch", [16, 17, 168, 256, 257])
@pytest.mark.parametrize(
    "pattern", ["random", "uniform", "tied", "skewed", "concentrated"]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_routing_decode_exact(batch, pattern, dtype):
    if get_arch() != "gfx1250":
        pytest.skip("Decode routing is configured for gfx1250.")
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    logits = make_logits(batch, pattern, dtype)
    reference = mod.routing_torch(logits, 4, sm_first=False)
    candidate = mod.routing(logits, 4, sm_first=False)
    assert candidate[0].block_m == reference[0].block_m
    for actual, expected in zip(tensors(candidate)[1:], tensors(reference)[1:]):
        assert torch.equal(actual.to(torch.int32), expected.to(torch.int32))
    torch.testing.assert_close(
        candidate[0].gate_scal, reference[0].gate_scal, rtol=0.01, atol=0.001
    )


@pytest.mark.parametrize("batch", [17, 168, 256])
@pytest.mark.parametrize("ep_rank", [0, 1])
def test_gpt_oss_ep_decode_exact(monkeypatch, batch, ep_rank):
    if get_arch() != "gfx1250":
        pytest.skip("GPT-OSS EP decode routing requires gfx1250.")
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(mod, "_GPT_OSS_FUSED_ROUTING", True)
    logits = make_logits(batch, "random", torch.bfloat16)
    expert_map = torch.full((129,), -1, dtype=torch.int32, device="cuda")
    # Reverse local storage order to check the global-to-local remap.
    start = 64 * ep_rank
    expert_map[start : start + 64] = torch.arange(
        63, -1, -1, dtype=torch.int32, device="cuda"
    )

    def check(result):
        assert result is not None
        rd, gather, scatter, gate_valid = result
        values, topk_ids = torch.topk(logits, 4, dim=-1)
        weights = torch.softmax(values.float(), dim=-1).flatten()
        local = expert_map[topk_ids].flatten()
        live = local >= 0
        assert torch.equal(rd.topk_ids.to(torch.int64), topk_ids)
        assert torch.equal(gate_valid, live.to(torch.int32))
        gates = live.nonzero().flatten()
        ordered = gates[torch.argsort(local[gates], stable=True)]
        n_live = ordered.numel()
        assert torch.equal(gather[:n_live].to(torch.int64), ordered)
        expected_scatter = torch.zeros_like(scatter)
        expected_scatter[ordered] = torch.arange(
            n_live, dtype=scatter.dtype, device="cuda"
        )
        assert torch.equal(scatter, expected_scatter)
        torch.testing.assert_close(rd.gate_scal[:n_live], weights[ordered], rtol=0, atol=0)
        assert torch.count_nonzero(gather[n_live:]) == 0
        assert torch.count_nonzero(rd.gate_scal[n_live:]) == 0

        hist = torch.bincount(local[live].to(torch.int64), minlength=64).to(torch.int32)
        raw = torch.cat((hist.new_zeros(1), hist.cumsum(0, dtype=torch.int32)))
        tiles = (hist + 15) // 16
        padded = torch.cat((hist.new_zeros(1), tiles.cumsum(0, dtype=torch.int32)))
        assert torch.equal(rd.expt_hist, hist)
        assert torch.equal(rd.expt_data.token_offs_raw, raw)
        assert torch.equal(rd.expt_data.token_offs_pad, padded)
        block_map = rd.expt_data.block_pid_map
        live_blocks = torch.arange(block_map.numel(), device="cuda") < padded[-1]
        tile_experts = torch.searchsorted(
            padded[1:].contiguous(),
            live_blocks.nonzero().flatten().to(padded.dtype),
            right=True,
        )
        tile_id = torch.arange(tile_experts.numel(), device="cuda") - padded[tile_experts]
        expected_map = ((tile_id << 16) | tile_experts).to(torch.int32)
        assert torch.equal(block_map[live_blocks], expected_map)
        assert (block_map[~live_blocks] == -1).all()

    check(mod.routing_gpt_oss_ep_decode(logits, 4, expert_map, 64))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mod.routing_gpt_oss_ep_decode(logits, 4, expert_map, 64)

    # A replay with no local work checks clears after a full mixed batch.
    for owner in (1 - ep_rank, ep_rank):
        logits.fill_(-10)
        logits[:, owner * 64 : owner * 64 + 8] = 1
        graph.replay()
        check(captured)

    # Cover all adjacency patterns of ties with distinct leading expert ids.
    logits.fill_(-10)
    ties = torch.tensor(
        [
            [3, 2, 1, 0],
            [2, 2, 1, 0],
            [2, 1, 1, 0],
            [2, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=logits.dtype,
        device="cuda",
    )
    logits[:8, [0, 64, 80, 127]] = ties
    graph.replay()
    check(captured)


def test_gpt_oss_ep_decode_leaves_cpu_to_caller(monkeypatch):
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(mod, "_GPT_OSS_FUSED_ROUTING", True)
    logits = torch.empty((168, 128), dtype=torch.bfloat16, device="cpu")
    expert_map = torch.empty((129,), dtype=torch.int32, device="cpu")
    assert mod.routing_gpt_oss_ep_decode(logits, 4, expert_map, 64) is None


@pytest.mark.parametrize("batch", [17, 168, 256])
@pytest.mark.parametrize("pattern", ["tied", "concentrated", "random"])
def test_preselected_routes_without_bitmatrix(monkeypatch, batch, pattern):
    if get_arch() != "gfx1250":
        pytest.skip("requires gfx1250 decode sort")
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    from aiter.ops.triton.moe.moe_routing.topk import topk

    logits = make_logits(batch, pattern, torch.bfloat16)
    gates, ids, _ = topk(logits, 4, weights_dtype=torch.float32, ids_dtype=torch.int32)
    candidate = mod.routing_from_topk(gates, ids)
    monkeypatch.setattr(mod, "_FUSED_ROUTING_DECODE", True)
    stock = mod.routing(logits, 4)
    torch.testing.assert_close(candidate[0].gate_scal, stock[0].gate_scal.float(), rtol=0, atol=0)
    for actual, expected in zip(tensors(candidate)[1:], tensors(stock)[1:]):
        torch.testing.assert_close(actual.to(torch.int32), expected.to(torch.int32), rtol=0, atol=0)
