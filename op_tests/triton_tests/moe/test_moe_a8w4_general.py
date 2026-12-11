# SPDX-License-Identifier: MIT
"""Exactness of AITER_GPT_OSS_MOE_GENERAL (paired+sparse FC1 rows, zero FC1 N tile,
FC2 zero weight K) at the non-primary gpt-oss decode points against the stock kernels.

Points (graph bs, intermediate): tp2-128k (48, 1440), tp1x2-32k (88, 2880),
tp1x2-128k (24, 2880), TP1 at bs168 (168, 2880), and the primary tp2-32k (168, 1440) where the flag must
change nothing. Weights carry the SGLang loader's zero padding (gate/up
interleaved FC1 rows after 2*I, FC2 packed K after I). Every arm must be
bitwise equal to stock for the FC1 intermediate and the scattered FC2 output,
eagerly and after a poisoned CUDA-graph replay, and must engage exactly the
features it names (launch audit).
"""

import importlib

import pytest
import torch

from aiter.ops.shuffle import moe_shuffle_weight
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.shuffle import moe_weight_decode_view, shuffle_scale_moe
from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
    assert_exact,
    down,
    make_inputs,
    up,
)

POINTS = {
    "tp2-32k": (168, 1440),
    "tp2-128k": (48, 1440),
    "tp1x2-32k": (88, 2880),
    "tp1x2-128k": (24, 2880),
    "tp1-c168": (168, 2880),  # bs 168 per replica (TP1)
}
# arm -> (general fc1, general fc2, declare FC1 zero N, declare FC2 zero K)
ARMS = {
    "stock": (False, False, True, True),
    "fc1_tiles": (True, False, False, True),
    "fc1_zero": (True, False, True, True),
    "fc2_tiles": (False, True, True, False),
    "fc2_wk": (False, True, True, True),
    "all": (True, True, True, True),
}


def cdiv(a, b):
    return -(-a // b)


def dims(inter):
    inter_g = cdiv(inter, 128) * 128  # gluon K alignment (SGLang _GLUON_K_ALIGN)
    inter_pad = cdiv(inter, 256) * 256  # FlyDSL storage alignment
    return inter_g, inter_pad


def make_weights(seed, inter, device="cuda", *, experts=128):
    """SGLang FlyDSL-layout storage with the gluon cut: FC1 [E, 2*I_pad, 3072] cut
    to N = 2*I_g (live 2*I rows first), FC2 [E, 3072, I_pad] cut to N = 2880 (live
    K = I). Zero padding as the loader leaves it."""
    inter_g, inter_pad = dims(inter)
    gen = torch.Generator(device=device).manual_seed(seed)
    weights = []
    for n, k, live_n, live_k, cut_n in (
        (2 * inter_pad, 3072, 2 * inter, 2880, 2 * inter_g),
        (3072, inter_pad, 2880, inter, 2880),
    ):
        raw = torch.randint(
            0, 256, (experts, n, k // 2), dtype=torch.uint8, device=device, generator=gen
        )
        raw[:, live_n:, :] = 0
        raw[:, :, live_k // 2 :] = 0
        scale = torch.randint(
            120, 125, (experts, n, k // 32), dtype=torch.uint8, device=device, generator=gen
        )
        bias = (
            torch.randn((experts, n), dtype=torch.float32, device=device, generator=gen)
            * 0.01
        )
        bias[:, live_n:] = 0
        w = moe_weight_decode_view(moe_shuffle_weight(raw.contiguous(), experts))
        del raw
        s, scale_layout = shuffle_scale_moe(
            scale.transpose(-1, -2), scale_kwidth=4, return_layout=True
        )
        weights.append(
            (w[:, :, : cut_n // 16], s[:, :, : cut_n // 32], bias[:, :cut_n], scale_layout)
        )
    return weights


class Audit:
    """Wraps the BM16 gluon kernel: records the feature constexprs per launch."""

    names = (
        "N",
        "K",
        "num_tokens",
        "grid_n",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "NUM_BUFFERS",
        "ROW_TILE_FACTOR",
        "SPARSE_ROW_WMMA",
        "SPARSE_ROW_EPILOGUE",
        "ZERO_PAD_N",
        "WEIGHT_K_LIMIT",
        "CLAMP_BOUNDS",
    )

    def __init__(self, kernel):
        self.kernel = kernel
        self.launches = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            rec = {k: bound.get(k) for k in self.names}
            rec["role"] = "fc1" if bound["APPLY_SWIGLU"] else "fc2"
            rec = {k: (int(v) if isinstance(v, bool) else v) for k, v in rec.items()}
            self.launches.append(rec)
            return launch(*pos, **kwargs)

        return checked

    def distinct(self):
        out = []
        for rec in self.launches:
            if rec not in out:
                out.append(rec)
        return out


# r2: no TP1 config keys for M <= 128 (tp1x2-128k: measured FC2 arms lose, FC1 arms flip
# sign), so the general flag must leave that point on stock kernels.
NOT_GENERALISED = {"tp1x2-128k"}


def expected_features(point, arm):
    """What each arm must launch (one FC1 and one FC2 record)."""
    batch, inter = POINTS[point]
    inter_g, _ = dims(inter)
    g1, g2, d1, d2 = ARMS[arm]
    if point in NOT_GENERALISED:
        g1 = g2 = False
    primary = point == "tp2-32k"
    paired = primary or g1
    fc1 = dict(
        N=2 * inter_g,
        K=2944,
        ROW_TILE_FACTOR=2 if paired else 1,
        SPARSE_ROW_WMMA=int(paired),
        ZERO_PAD_N=int(paired and d1),
        BLOCK_N=128 if paired else 256,
        BLOCK_K=128 if paired else 256,
    )
    wk_tiles = g2 and inter == 2880
    fc2 = dict(
        N=2880,
        K=inter_g,
        ROW_TILE_FACTOR=1,
        ZERO_PAD_N=0,
        WEIGHT_K_LIMIT=inter if (d2 and (primary or g2)) else 0,
        BLOCK_N=256,
        BLOCK_K=128 if wk_tiles else 256,
    )
    return fc1, fc2


def load_module(monkeypatch):
    monkeypatch.setenv("AITER_32K_MOE_UP_ROW_TILES", "1")
    monkeypatch.setenv("AITER_GPT_OSS_SPARSE_FC1_WMMA", "1")
    monkeypatch.setenv("AITER_GPT_OSS_SPARSE_FC1_EPILOGUE", "1")
    monkeypatch.delenv("AITER_GPT_OSS_MOE_GENERAL", raising=False)
    routing_mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(routing_mod, "is_tdm_avail", lambda: False)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    mod = importlib.reload(mod)
    # The unwrapped kernel: every arm gets a fresh audit around it (never nested).
    mod._ow_kernel = mod._moe_gemm_a8w4_decode_gluon
    return mod


def run_arm(mod, monkeypatch, arm, case, weights, inter):
    g1, g2, d1, d2 = ARMS[arm]
    monkeypatch.setattr(mod, "_MOE_GENERAL_FC1", g1)
    monkeypatch.setattr(mod, "_MOE_GENERAL_FC2", g2)
    audit = Audit(mod._ow_kernel)
    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", audit)
    zn = 2 * inter if d1 else None
    zk = inter if d2 else None

    def fc1():
        return up(
            lambda *a, **k: mod.moe_gemm_a8w4(*a, zero_padded_N=zn, **k), case, weights
        )

    def fc2(inter_out):
        return down(
            lambda *a, **k: mod.moe_gemm_a8w4(*a, zero_padded_K=zk, **k),
            inter_out,
            case,
            weights,
            True,
        )

    return fc1, fc2, audit


@pytest.mark.parametrize("point", list(POINTS))
@pytest.mark.parametrize("pattern", ["random", "skewed", "concentrated", "tied"])
def test_moe_general_exact(monkeypatch, point, pattern):
    if get_arch() != "gfx1250":
        pytest.skip("gfx1250 only")
    batch, inter = POINTS[point]
    mod = load_module(monkeypatch)
    case = make_inputs(batch, pattern)
    weights = make_weights(61 + inter // 1440, inter)
    try:
        fc1, fc2, _ = run_arm(mod, monkeypatch, "stock", case, weights, inter)
        ref_mid = fc1()
        ref_out = fc2(ref_mid)
        assert bool(ref_out.float().abs().sum() > 0)
        for arm in ARMS:
            fc1, fc2, audit = run_arm(mod, monkeypatch, arm, case, weights, inter)
            mid = fc1()
            out = fc2(mid)
            assert_exact(mid, ref_mid)
            assert_exact(out, ref_out)
            seen = audit.distinct()
            want1, want2 = expected_features(point, arm)
            assert len(seen) == 2, seen
            got1, got2 = seen
            assert got1["role"] == "fc1" and got2["role"] == "fc2", seen
            for want, got in ((want1, got1), (want2, got2)):
                assert {k: got[k] for k in want} == want, (arm, got, want)
            assert got1["num_tokens"] == 4 * batch and got2["num_tokens"] == 4 * batch
            # Poisoned graph replay with the arm's launches.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_mid = fc1()
                g_out = fc2(g_mid)
            g_mid.view(torch.uint8).fill_(0x7F)
            g_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert_exact(g_mid, ref_mid)
            assert_exact(g_out, ref_out)
            graph.reset()
    finally:
        monkeypatch.undo()
        importlib.reload(importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4"))


def test_moe_general_env_parse():
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    assert mod._parse_moe_general("") == (False, False)
    assert mod._parse_moe_general("0") == (False, False)
    assert mod._parse_moe_general("fc1") == (True, False)
    assert mod._parse_moe_general("fc2") == (False, True)
    assert mod._parse_moe_general("fc1,fc2") == (True, True)
    assert mod._parse_moe_general("1") == (True, True)
    with pytest.raises(ValueError):
        mod._parse_moe_general("fc3")


def test_moe_general_ep_masked_replay(monkeypatch):
    if get_arch() != "gfx1250":
        pytest.skip("gfx1250 only")
    mod = load_module(monkeypatch)
    routing = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    batch, topk, experts, block_m = 168, 4, 64, 16
    n_gates = batch * topk
    device = "cuda"
    row = torch.arange(batch, dtype=torch.int32, device=device)
    ids = torch.stack((row * 0, 16 + row % 16, 64 + row % 16, 96 + row % 16), dim=1)
    # A paired dense tile, many sparse tiles, and tokens with no local routes.
    ids[-7:, 0] = 120
    ids[-7:, 1] += 64
    gen = torch.Generator(device=device).manual_seed(9413)
    gates = torch.randn((batch, topk), dtype=torch.float32, device=device, generator=gen)
    gates = gates.softmax(dim=1)
    expert_map = torch.full((129,), -1, dtype=torch.int32, device=device)
    expert_map[:experts] = torch.arange(experts, dtype=torch.int32, device=device)
    live = torch.full((1,), batch, dtype=torch.int32, device=device)
    buffers = routing._compute_expt_data_internal(experts, n_gates, block_m, ids.device)
    hist, gather, scatter, gammas, valid, _ = routing.ep_sort_routing(
        gates, ids, expert_map, experts, live, batch, topk, n_gates, buffers
    )
    hist = hist[:experts]
    rd = routing.RoutingData(
        block_m, gammas, hist, experts, topk, routing.ExptData(hist, *buffers[:3])
    )
    local_rows = int(hist.sum().item())
    hidden = torch.randn((batch, 2944), dtype=torch.float32, device=device, generator=gen)
    hidden[:, 2880:] = 0
    scale = torch.full((), 0.03125, dtype=torch.float32, device=device)
    source = (gather.long() // topk).clamp(0, batch - 1)
    x = (hidden[source] * 0.1 / scale).to(torch.float8_e4m3fn)
    inputs = x, scale, rd, scatter
    weights = make_weights(61, 2880, experts=experts)

    def fc1(declare):
        return up(
            lambda *a, **kw: mod.moe_gemm_a8w4(*a, zero_padded_N=declare, **kw),
            inputs,
            weights,
        )

    def fc2(mid, declare):
        return down(
            lambda *a, **kw: mod.moe_gemm_a8w4(
                *a, zero_padded_K=declare, gate_valid=valid, **kw
            ),
            mid,
            inputs,
            weights,
            True,
        )

    try:
        monkeypatch.setattr(mod, "_MOE_GENERAL_FC1", True)
        monkeypatch.setattr(mod, "_MOE_GENERAL_FC2", True)
        monkeypatch.setattr(mod, "_GPT_OSS_FC1_EPILOGUE_ROW8", True)
        ref_mid = fc1(None)
        ref_out = fc2(ref_mid, None)
        assert bool(ref_out[:-7].abs().sum() > 0)
        assert bool((ref_out[-7:] == 0).all())
        mid = fc1(5760)
        out = fc2(mid, 2880)
        assert_exact(mid[:local_rows], ref_mid[:local_rows])
        assert_exact(out, ref_out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mid = fc1(5760)
            out = fc2(mid, 2880)
        mid.view(torch.uint8).fill_(0x7F)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert_exact(mid[:local_rows], ref_mid[:local_rows])
        assert_exact(out, ref_out)
    finally:
        monkeypatch.undo()
        importlib.reload(mod)
