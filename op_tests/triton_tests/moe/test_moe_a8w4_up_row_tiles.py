# SPDX-License-Identifier: MIT
"""Exact stage and replay checks for opt-in c168 up row tiles."""

import importlib

import pytest
import torch

from aiter.ops.shuffle import moe_shuffle_weight
from aiter.ops.triton.moe.moe_routing.routing import routing
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.shuffle import moe_weight_decode_view, shuffle_scale_moe


def load_wrapper(monkeypatch, enabled):
    monkeypatch.setenv("AITER_32K_MOE_UP_ROW_TILES", str(int(enabled)))
    module = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    return importlib.reload(module).moe_gemm_a8w4


def disable_tdm_gather(monkeypatch):
    # Match SGLang's serving setup: the gfx1250 TDM routing gather is disabled.
    module = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(module, "is_tdm_avail", lambda: False)


def make_weights(seed, device="cuda", *, full_fc2_k=False):
    gen = torch.Generator(device=device).manual_seed(seed)
    weights = []
    # Keep the serving storage padding: H2880 ->3072, I1440 ->1536.
    for n, k, live_n, live_k in ((3072, 3072, 2880, 2880), (3072, 1536, 2880, 1440)):
        if full_fc2_k and k == 1536:
            live_k = k
        raw = torch.randint(
            0, 256, (128, n, k // 2), dtype=torch.uint8, device=device, generator=gen
        )
        raw[:, live_n:, :] = 0
        raw[:, :, live_k // 2 :] = 0
        # Vary expert/N/K scales to expose descriptor indexing errors when BK
        # changes. Constant scales hide wrong scale-tile offsets.
        scale = torch.randint(
            120, 125, (128, n, k // 32), dtype=torch.uint8, device=device, generator=gen
        )
        bias = (
            torch.randn((128, n), dtype=torch.float32, device=device, generator=gen)
            * 0.01
        )
        bias[:, live_n:] = 0
        w = moe_weight_decode_view(moe_shuffle_weight(raw.contiguous(), 128))
        s, scale_layout = shuffle_scale_moe(
            scale.transpose(-1, -2), scale_kwidth=4, return_layout=True
        )
        cut_n = 3072 if k == 3072 else 2880
        weights.append(
            (
                w[:, :, : cut_n // 16],
                s[:, :, : cut_n // 32],
                bias[:, :cut_n],
                scale_layout,
            )
        )
    return weights


def make_inputs(batch, pattern, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(3000 + batch)
    logits = torch.randn(
        (batch, 128), dtype=torch.float32, device=device, generator=gen
    )
    if pattern == "tied":
        logits.zero_()
    elif pattern == "concentrated":
        logits[:, :4] += 100
    elif pattern == "skewed":
        logits[:, :16] += 4
    elif pattern == "uniform":
        ids = (torch.arange(batch * 4, device=device).view(batch, 4) % 128).long()
        logits.fill_(-100)
        logits.scatter_(1, ids, 1)
    else:
        assert pattern == "random"
    rd, gather, scatter = routing(logits, 4, sm_first=False)
    assert rd.block_m == 16
    x = (
        torch.randn((batch, 2944), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.1
    )
    x[:, 2880:] = 0
    scale = torch.full((), 0.03125, dtype=torch.float32, device=device)
    xq = (x[gather.long() // 4].float() / scale).to(torch.float8_e4m3fn)
    return xq, scale, rd, scatter


def up(moe, inputs, weights):
    x, scale, rd, _ = inputs
    w, ws, bias, scale_layout = weights[0]
    return moe(
        x,
        w,
        None,
        ws,
        scale,
        scale,
        bias,
        rd,
        swizzle_mx_scale=scale_layout,
        out_dtype=x.dtype,
        apply_swiglu=True,
        alpha=1.702,
        limit=7.0,
        preshuffled=True,
        backend="gluon",
    )


def down(moe, intermediate, inputs, weights, scatter_output):
    _, scale, rd, scatter = inputs
    w, ws, bias, scale_layout = weights[1]
    return moe(
        intermediate,
        w,
        None,
        ws,
        scale,
        None,
        bias,
        rd,
        scatter_indx=scatter if scatter_output else None,
        gammas=rd.gate_scal,
        swizzle_mx_scale=scale_layout,
        out_dtype=torch.bfloat16,
        preshuffled=True,
        backend="gluon",
    )


def assert_exact(a, b):
    assert bool(torch.isfinite(a.float()).all())
    assert bool(torch.isfinite(b.float()).all())
    # equal() is not available for float8 on every supported torch build.
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("seed", [51, 52])
@pytest.mark.parametrize("batch", [8, 44, 168])
@pytest.mark.parametrize(
    "pattern", ["random", "uniform", "tied", "skewed", "concentrated"]
)
def test_up_row_tiles_exact(monkeypatch, batch, pattern, seed):
    if get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Up row tiles require gfx1250.")
    disable_tdm_gather(monkeypatch)
    inputs, weights = make_inputs(batch, pattern), make_weights(seed)
    try:
        baseline = load_wrapper(monkeypatch, False)
        a_up = up(baseline, inputs, weights)
        a_down = down(baseline, a_up, inputs, weights, False)
        a_final = down(baseline, a_up, inputs, weights, True)
        candidate = load_wrapper(monkeypatch, True)
        b_up = up(candidate, inputs, weights)
        b_down = down(candidate, a_up, inputs, weights, False)
        b_final = down(candidate, b_up, inputs, weights, True)
        assert_exact(a_up, b_up)
        assert_exact(a_down, b_down)
        assert_exact(a_final, b_final)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_up = up(candidate, inputs, weights)
            graph_down = down(candidate, a_up, inputs, weights, False)
            graph_final = down(candidate, graph_up, inputs, weights, True)
        graph_up.view(torch.uint8).fill_(0x7F)
        graph_down.fill_(float("nan"))
        graph_final.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert_exact(a_up, graph_up)
        assert_exact(a_down, graph_down)
        assert_exact(a_final, graph_final)
    finally:
        # Restore the module flag as well as the process environment.
        load_wrapper(monkeypatch, False)
