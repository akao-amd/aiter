# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the gfx1250 MegaMoE TP kernel: symmetric arena, buffers, the dispatch
paths (small / mid / big M) and launches."""

from __future__ import annotations

import csv
import dataclasses
import functools
import os
import time

import flydsl.expr as fx
import torch
import torch.distributed as dist

from ..mega_moe_tp.mega_moe_tp import SymmetricArena
from ..tensor_shim import _preload_compiled, _run_compiled, ptr_arg
from .config import (
    CT_ERR,
    CTRL_INTS,
    FLAG_INTS,
    LL_TOKENS,
    MAX_TP,
    TS_INTS,
    TS_N,
    GemmCfg,
    LaunchCfg,
    ll_bytes,
    tcnt_ints,
)
from .kernel import compile_mega_moe_tp_1250
from .resources import CompiledResources, ResidencyProof, ResourceRefusal

__all__ = ["GptOssMegaMoEEngine", "MegaMoeTP1250Engine", "default_launch_cfg"]

# AR mode: above this many tokens Y is reduce-scatter + all-gather (MEGA_AR_TWO_MIN)
AR_TWO_MIN = int(os.environ.get("MEGA_AR_TWO_MIN", "512"))


TUNED_CSV = os.path.join(os.path.dirname(__file__), "tuned_mega_moe_tp.csv")


@functools.cache
def _tuned_rows() -> dict:
    """(model_dim, experts, inter per rank, tp, tokens, mode) -> override string, from
    tuned_mega_moe_tp.csv (columns: model_dim,experts,inter,tp,tokens,mode,cfg; mode
    empty (both), ar or ag_rs; cfg in the MEGA_CFG syntax, fields separated by ';')"""
    rows = {}
    if os.path.exists(TUNED_CSV):
        with open(TUNED_CSV) as f:
            for row in csv.DictReader(f):
                key = tuple(int(row[k]) for k in ("model_dim", "experts", "inter", "tp", "tokens"))
                key += ((row.get("mode") or "").strip(),)
                rows[key] = row["cfg"].replace(";", ",")
    return rows


def _apply(cfg: LaunchCfg, ov: str) -> LaunchCfg:
    """overrides "field=value,..." (g1.tile_m=128: a GemmCfg field)"""
    for f in filter(None, ov.split(",")):
        k, v = f.split("=")
        if "." in k:  # g1.tile_m=128: a GemmCfg field
            g, k = k.split(".")
            sub = dataclasses.replace(getattr(cfg, g), **{k: int(v)})
            cfg = dataclasses.replace(cfg, **{g: sub})
        else:
            cfg = dataclasses.replace(cfg, **{k: type(getattr(cfg, k))(int(v))})
    return cfg


def default_launch_cfg(tokens: int, model_dim: int = 4096, shape=None, mode: str = "",
                       sh8: bool = False) -> LaunchCfg:
    """The launch config of a batch of (global) tokens: its dispatch path and tiles,
    then the tuned row of shape = (experts, inter per rank, tp) at these tokens if
    tuned_mega_moe_tp.csv has one (then the row of this mode: ar / ag_rs), then
    MEGA_CFG="field=value,..." (experiments)."""
    cfg = _default_launch_cfg(tokens, model_dim)
    if shape is not None:
        # rows of mode "" and this mode; with the A8W8 shared expert (sh8) then the rows
        # of mode sh8 / <mode>_sh8
        modes = [""] + ([mode] if mode else [])
        if sh8:
            modes += ["sh8"] + ([mode + "_sh8"] if mode else [])
        key = _tuned_key(tokens, model_dim, shape, modes)
        for mo in modes:
            cfg = _apply(cfg, _tuned_rows().get((model_dim, *shape, key, mo), ""))
    return _apply(cfg, os.environ.get("MEGA_CFG", ""))


def _regime(tokens: int, model_dim: int):
    d = _default_launch_cfg(tokens, model_dim)
    return d.path, d.g1.tile_m, tokens <= LL_TOKENS


def _tuned_key(tokens: int, model_dim: int, shape, mode: str) -> int:
    """The tuned row serving these tokens: their own, else (as guard rows) the next
    tuned token count above of the same default regime (dispatch path, G1 tile_m, LL
    or not), so tokens between tuned points keep the tuned tiles instead of falling
    back to the heuristic defaults. MEGA_TUNED_KEY=<tokens> forces a row (-1: none)."""
    env = os.environ.get("MEGA_TUNED_KEY", "")
    if env:
        return int(env)
    modes = (mode,) if isinstance(mode, str) else tuple(mode)
    keys = sorted({k[4] for k in _tuned_rows() if k[:4] == (model_dim, *shape) and k[5] in ("",) + modes})
    if tokens in keys or os.environ.get("MEGA_TUNED_BUCKET", "1") != "1":
        return tokens
    reg = _regime(tokens, model_dim)
    for k in keys:
        if k > tokens:
            return k if _regime(k, model_dim) == reg else tokens
    return tokens


def _default_launch_cfg(tokens: int, model_dim: int = 4096) -> LaunchCfg:
    # weights read once per launch at small M: a streaming TDM temporal hint on the B
    # loads (gemm_tile tdm_b_th; 1 / 3 / 4 / 6 alike) is -5~8% at 16..512 tokens;
    # at 8 and from 8192 (an expert's weights re-read by its m-tiles) it costs
    th = 6 if 16 <= tokens <= 512 else 0
    if tokens <= 256:
        # with the hint, G1 in 256-deep K stages (2 buffers) is a little better
        g = (GemmCfg(tile_m=16, tile_n=256, tile_k=256, num_buffers=2, b_th=th) if th
             else GemmCfg(tile_m=16, tile_n=256))
        # G2 (N = H) in wider tiles: half the tasks, so half the per-task fixed cost
        # (prologue, epilogue) a persistent CTA pays serially; 1024 wide at 64 tokens
        # 2 CTAs per CU with 1024-wide G2 tiles: at 64 tokens; for H5120 (DSv4.1) also
        # at 16 / 128 / 256 (-1~6%; H4096: +1~2% at 128 / 256)
        wide = (tokens == 64 or (model_dim >= 5120 and tokens in (16, 128, 256))) and model_dim % 1024 == 0
        g2 = GemmCfg(tile_m=16, tile_n=1024 if wide else 512, num_buffers=2, b_th=th)
        # tuned (TP4, scripts/tune_mm.py): 2 CTAs per CU up to 64 tokens (cheaper
        # grid syncs, few tiles anyway), 3 from 128 (more weight streams in flight);
        # every CTA counts the routes itself (no barrier 1), static task order
        return LaunchCfg(
            "small", g, g2, cta_per_cu=2 if wide else 3, place_rpw=1, dyn=False,
            local_hist=True,
            df2=tokens <= 128,  # G2 -> RS by m-tile counts (no barrier 4; wide G2 tiles)
            df0=tokens <= 64,  # placement -> G1 by expert counts (no barrier 2)
        )
    # mid / big: 128-row tiles re-read each expert's weights half as often; their
    # LDS (2 K-stages of 256) allows 2 CTAs per CU
    g = GemmCfg(tile_m=128, tile_n=256, tile_k=256, num_buffers=2)
    # from 4096 tokens: RS partials stay in the own arena and owners pull them
    # (scattered remote stores cost a fixed overhead per row), as int8 + e8m0 per
    # 32 (logits_diff ~7.5e-5 vs ~6.9e-6, gate 1e-2); below, both cost a little
    q8 = tokens >= 4096
    if tokens <= 2048:
        # 3 CTAs per CU (a 128-row tile's 424 VGPRs allow 2): smaller tiles, more
        # tiles in flight; 32-row tiles up to 1024 tokens, 64-row at 2048
        tm = 32 if tokens <= 1024 else 64
        gs = GemmCfg(tile_m=tm, tile_n=256, tile_k=256, num_buffers=2, b_th=th)
        # G2 in 512-wide tiles (tile_k 128 for the LDS); at 2048 its 64-row tile then
        # needs 2 CTAs per CU
        g2 = GemmCfg(tile_m=tm, tile_n=512, tile_k=128, num_buffers=2 if tokens <= 1024 else 3,
                     b_th=th)
        # (local_hist + df0 + static order: -4% at 512 for H4096 / E256, +3% for DSv4.1)
        return LaunchCfg("mid", gs, g2, cta_per_cu=3 if tokens <= 1024 else 2,
                         place_rpw=1 if tokens <= 512 else 4)
    if tokens <= 8192:
        return LaunchCfg("mid", g, g, cta_per_cu=2, place_rpw=16, rs_pull=q8, rs_q8=q8)
    return LaunchCfg("big", g, g, cta_per_cu=2, place_rpw=32, rs_pull=True, rs_q8=q8)


class MegaMoeTP1250Engine:
    """ag_rs: forward(x [m, H] own rows, topk_weights / topk_ids [m, topk]) -> y [m, H],
    y = the TP layer's output rows of this rank's tokens."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        model_dim: int,
        inter_dim: int,
        experts: int,
        topk: int,
        max_local_tokens: int,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        activation: str = "swiglu",
        swiglu_limit: float | None = None,
        situ_beta: float = 1.0,
        situ_linear_beta: float = 1.0,
        group=None,
        device: torch.device | None = None,
        cfg_fn=default_launch_cfg,
        shared_w1: torch.Tensor | None = None,
        shared_w1_scale: torch.Tensor | None = None,
        shared_w2: torch.Tensor | None = None,
        shared_w2_scale: torch.Tensor | None = None,
    ):
        if not 1 <= world_size <= MAX_TP:
            raise ValueError(f"tp {world_size} not in [1, {MAX_TP}]")
        if model_dim % 512 or inter_dim % 64:
            raise ValueError(f"h{model_dim} i{inter_dim}: need h % 512, i % 64")
        self.rank, self.tp = int(rank), int(world_size)
        # an inter dim off the 128 grid (DSv4.1: 576 per TP4 rank) runs as I (the next
        # multiple of 128) with the weights at their own Ip: w1 [E, 2 Ip, H / 2],
        # w2 [E, H, Ip / 2] (preshuffled as is, nothing read past Ip); only w2's e8m0
        # scales are padded to I / 32 columns (with 0: the tail k-blocks scale to ~0)
        self.Ip = inter_dim
        inter_dim = (inter_dim + 127) // 128 * 128
        self.H, self.I, self.E, self.K = model_dim, inter_dim, experts, topk
        self.mmax = int(max_local_tokens)
        self.act = activation
        if swiglu_limit is None:
            swiglu_limit = 7.0 if activation == "swiglu" else float("inf")
        self.swiglu_limit = float(swiglu_limit)
        self.situ = (float(situ_beta), float(situ_linear_beta))
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(self.device)
        self.n_cu = int(props.multi_processor_count)
        self.cfg_fn = cfg_fn
        self.set_weights(w1, w1_scale, w2, w2_scale)
        # sh8 (MiniMax-M3.1): the last expert (id experts - 1) is the shared expert, A8W8:
        # its MXFP8 weights in the grouped path's fused-shared layouts (moe_shuffle_weight /
        # moe_shuffle_scale of one expert: w1 [1, 2 I, H] GUGU, w2 [1, H, I]); w1 / w2 then
        # hold the experts - 1 routed experts
        self.sh8 = shared_w1 is not None
        self.sw = tuple(t.contiguous() for t in (shared_w1, shared_w1_scale, shared_w2,
                                                 shared_w2_scale)) if self.sh8 else None

        tot, H, K = self.mmax * self.tp, model_dim, topk
        # the arena base and yred (LL items, Y rows: what peers write and this rank polls) on
        # multiples of MEGA_ARENA_ALIGN bytes (0: off). A small arena (< 10 MB: inside a
        # caching-allocator block, yred at any 256 B offset) cost AR 2~3 us at 8..32 tokens
        # (DSv4.1 AR 8: 30.4 vs 27.6 us with tp * max_local_tokens = 32 vs >= 2048); the base
        # alone does nothing, ag_rs is unchanged (MEGA_ARENA_ALIGN_R: the aligned regions)
        al = int(os.environ.get("MEGA_ARENA_ALIGN", str(2 << 20)))
        arena = SymmetricArena(group=group, device=self.device, align=al)
        alr = os.environ.get("MEGA_ARENA_ALIGN_R", "yred").split(",")
        self._xq = arena.reserve("xq", (tot, H // 2), torch.uint8)
        self._xs = arena.reserve("xs", (tot, H // 32), torch.uint8)
        self._ids = arena.reserve("ids", (tot, K), torch.int32)
        self._tw = arena.reserve("tw", (tot, K), torch.float32)
        # sh8 (ag_rs, not LL): the AG rows as MXFP8 too (the shared expert's activations)
        if self.sh8:
            # (whole shared m-tiles + a spare tile: sh_dir reads stage 1's A here)
            shcap = (tot + 127) // 128 * 128 + 128
            self._xq8 = arena.reserve("xq8", (shcap, H), torch.uint8)
            self._xs8 = arena.reserve("xs8", (shcap, H // 32), torch.uint8)
        self._recv = arena.reserve("recv", (self.tp, self.mmax, H), torch.bfloat16,
                                   align=al if "recv" in alr else 0)
        # AR two-step Y: every rank's reduced rows, read by the others; ag_rs (<= LL_TOKENS
        # tokens): the LL items of ag_ll / rs_ll, both epoch parities
        ll = 2 * ll_bytes(H, K, self.tp, LL_TOKENS // self.tp, sh8=self.sh8) // 2
        self._yred = arena.reserve("yred", (max(self.tp * self.mmax * H, ll),), torch.bfloat16,
                                   align=al if "yred" in alr else 0)
        self._flag = arena.reserve("flag", (FLAG_INTS,), torch.int32, align=al if "flag" in alr else 0)
        arena.commit()
        self.arena = arena
        self._group = group
        dev = self.device
        self.ctrl = torch.zeros(CTRL_INTS + TS_INTS, dtype=torch.int32, device=dev)
        # the routed-row buffers (contiguous-M, every expert's rows tile aligned)
        am = 256  # the largest tile_m of any LaunchCfg
        self.cm = (tot * K + experts * am + am - 1) // am * am
        self.a1 = torch.zeros((self.cm, H // 2), dtype=torch.uint8, device=dev)
        self.a1s = torch.zeros((self.cm, H // 32), dtype=torch.uint8, device=dev)
        self.a2 = torch.zeros((self.cm, inter_dim // 2), dtype=torch.uint8, device=dev)
        self.a2s = torch.zeros(
            (self.cm * (inter_dim // 32) + 4096,), dtype=torch.uint8, device=dev
        )
        self.gout = torch.empty((self.cm, H), dtype=torch.bfloat16, device=dev)
        # sh8: the shared expert's MXFP8 rows (row = its slot in the expert): stage-1 input
        # (placement) and scales (row-major e8m0), stage-1 output and its scales (kernel SHCAP)
        if self.sh8:
            shcap = (tot + 127) // 128 * 128 + 128
            self.sa1 = torch.zeros((shcap, H), dtype=torch.uint8, device=dev)
            self.sa1s = torch.zeros((shcap, H // 32), dtype=torch.uint8, device=dev)
            self.sa2 = torch.zeros((shcap, inter_dim), dtype=torch.uint8, device=dev)
            self.sa2s = torch.zeros((shcap * (inter_dim // 32) + 4096,), dtype=torch.uint8, device=dev)
        self.psum = torch.zeros(1024, dtype=torch.int32, device=dev)
        self.rpos = torch.empty(tot * K, dtype=torch.int32, device=dev)
        # per-m-tile completion counts: [epoch parity][G1, G2][m-tile]
        self.tcnt = torch.zeros(tcnt_ints(self.cm), dtype=torch.int32, device=dev)
        self.y = torch.empty((self.mmax, H), dtype=torch.bfloat16, device=dev)
        self._launchers: dict = {}
        self._ready: set = set()  # configs every rank has compiled

    def set_weights(self, w1, w1_scale, w2, w2_scale) -> None:
        self.w = tuple(t.contiguous() for t in (w1, w1_scale, w2, w2_scale))

    def launcher(self, cfg: LaunchCfg):
        fn = self._launchers.get(cfg)
        if fn is None:
            fn = compile_mega_moe_tp_1250(
                H=self.H,
                I=self.I,
                E=self.E,
                TOPK=self.K,
                tp=self.tp,
                mmax=self.mmax,
                act=self.act,
                n_cu=self.n_cu,
                cfg=cfg,
                Ip=self.Ip,
            )[0]
            self._launchers[cfg] = fn
        return fn

    def forward(self, x, topk_weights, topk_ids, out=None, cfg: LaunchCfg | None = None,
                _m_override=False):
        m = int(x.shape[0])
        if m > self.mmax and not _m_override:
            raise ValueError(f"{m} local tokens > max_local_tokens {self.mmax}")
        if out is None:
            out = self.y[:m]
        if m == 0:
            return out
        cfg = cfg or self.cfg_fn(m * self.tp, self.H, (self.E, self.Ip, self.tp), mode="ag_rs",
                                 **({"sh8": True} if self.sh8 else {}))
        if not cfg.ar:
            # ag_rs: write the AG rows and RS partials the peers read through at system
            # scope instead of a writeback before the signal (MEGA_RS_WT=1: on; measured
            # neutral on gfx1250 TP4, so off by default)
            cfg = dataclasses.replace(cfg, rs_wt=os.environ.get("MEGA_RS_WT", "0") == "1")
            # small M: the AG as LL items (-2~16 us at 8..256 tokens; MEGA_AG_LL=0: off),
            # and the RS partials too (another -4~10 us; MEGA_RS_LL=0: off)
            if (m * self.tp <= LL_TOKENS and os.environ.get("MEGA_AG_LL", "1") == "1"
                    and not (cfg.ag_split or cfg.q_once or cfg.self_place or cfg.q_place)):
                rsl = (os.environ.get("MEGA_RS_LL", "1") == "1"
                       and not (cfg.rs_pull or cfg.rs_q8 or cfg.y_tdm))
                cfg = dataclasses.replace(cfg, ag_ll=True, rs_ll=rsl or cfg.rs_ll)
        # (the yred size: LL_TOKENS tokens; AR: rs_ll only, below the two-step Y)
        if cfg.ag_ll and (cfg.ar or m * self.tp > LL_TOKENS):
            cfg = dataclasses.replace(cfg, ag_ll=False)
        if cfg.rs_ll and (m * self.tp > LL_TOKENS or cfg.ar_two
                          or (not cfg.ar and not cfg.ag_ll)):
            cfg = dataclasses.replace(cfg, rs_ll=False)
        if self.sh8 and not cfg.sh8:
            # (the shared bodies take ~340~420 VGPRs: at most 2 waves a SIMD, i.e. 2 CTAs of
            # 4 waves a CU, keep a margin)
            cfg = dataclasses.replace(cfg, sh8=True, cta_per_cu=min(
                cfg.cta_per_cu, 8 // (cfg.g1.m_warp * cfg.g1.n_warp)))
            if cfg.align_m > cfg.s1.tile_m:
                # the shared tiles' rows are whole routed alignments (the completion counts
                # index routed-size m-tiles): 4 waves along M, 128 columns (2 x 2 waves of 256
                # columns need 512 VGPRs at 128 rows: the whole budget of 2 CTAs a CU); k128
                # stages (LDS); no streaming hint: its weights are re-read by every m-tile
                sg = dict(tile_m=cfg.align_m, m_warp=4, n_warp=1, tile_n=128, tile_k=128,
                          num_buffers=2, b_th=0)
                cfg = dataclasses.replace(cfg, s1=dataclasses.replace(cfg.s1, **sg),
                                          s2=dataclasses.replace(cfg.s2, **sg))
                if cfg.align_m >= 128:
                    # 2 x 2 waves of 256 columns halve the A re-reads (-7~10% at 16384 / 32768
                    # tokens; exactly the 512 VGPRs of 2 CTAs a CU, under the waves_per_eu
                    # hint); m-tile major order (the m-tile's A rows stay cached: -1~2%)
                    sg = dict(m_warp=2, n_warp=2, tile_n=256)
                    cfg = dataclasses.replace(cfg, s1=dataclasses.replace(cfg.s1, **sg),
                                              s2=dataclasses.replace(cfg.s2, **sg), sh_ord=1)
            if cfg.path == "mid" and (cfg.ar or cfg.ag_ll):
                # sh8 runs the static order with per-CTA routing counts (the small path's
                # dataflow): the mid path up to the LL token limit (512 tokens)
                cfg = dataclasses.replace(cfg, dyn=False, local_hist=True, df0=True, df1=True,
                                          place_rpw=1, q_place=False)
        if (self.sh8 and not cfg.ar and not cfg.ag_ll and not cfg.sh_dir and cfg.dyn
                and self.mmax % 128 == 0 and os.environ.get("MEGA_SH_DIR", "1") == "1"):
            # ag_rs from the arena: stage 1 of the shared expert reads the arena's MXFP8 rows
            # (-3~4% at 16384 / 32768 tokens: placement copies no MXFP8 rows)
            cfg = dataclasses.replace(cfg, sh_dir=True)
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        peers = [int(b) for b in self.arena.base_ptrs] + [0] * (MAX_TP - self.tp)
        w1, w1s, w2, w2s = self.w

        def p(t):
            return ptr_arg(t, fx.Int32)

        args = (
            p(w1),
            p(w1s),
            p(w2),
            p(w2s),
            p(self.a1),
            p(self.a1s),
            p(self.a2),
            p(self.a2s),
            p(self.gout),
            p(self.psum),
            self.psum.data_ptr(),
            self.a1.data_ptr(),
            self.a1s.data_ptr(),
            self.gout.data_ptr(),
            x.data_ptr(),
            ids.data_ptr(),
            tw.data_ptr(),
            out.data_ptr(),
            self.ctrl.data_ptr(),
            self.rpos.data_ptr(),
            self.tcnt.data_ptr(),
            *peers,
            self._xq.offset,
            self._xs.offset,
            self._ids.offset,
            self._tw.offset,
            self._recv.offset,
            self._flag.offset,
            self._yred.offset,
            self.rank,
            m,
            self.cm,
            self.swiglu_limit,
            self.situ[0],
            self.situ[1],
            *((p(self.sw[0]), p(self.sw[1]), p(self.sw[2]), p(self.sw[3]),
               p(self._xq8.local if cfg.sh_dir else self.sa1),
               p(self._xs8.local if cfg.sh_dir else self.sa1s),
               p(self.sa2), p(self.sa2s), self.sa1.data_ptr(), self.sa1s.data_ptr(),
               self._xq8.offset, self._xs8.offset)
              if self.sh8 else
              (p(w1), p(w1s), p(w2), p(w2s), p(self.a1), p(self.a1s), p(self.a2), p(self.a2s),
               self.a1.data_ptr(), self.a1s.data_ptr(), 0, 0)),
            torch.cuda.current_stream(),
        )
        if cfg not in self._ready:
            # a new kernel: every rank compiles it first, then all launch together (a rank
            # still compiling would leave the others' cross-rank polls to time out)
            t0 = time.time()
            _preload_compiled(self.launcher(cfg), *args)
            t1 = time.time()
            if self.tp > 1 and dist.is_initialized():
                dist.barrier(group=self._group)
            t2 = time.time()
            self._ready.add(cfg)
            _run_compiled(self.launcher(cfg), *args, specialization_key=cfg)
            if os.environ.get("MEGA_FIRST_DBG") == "1":
                print(f"[mega first] rank{self.rank} m={m} preload {t1 - t0:.2f}s barrier "
                      f"{t2 - t1:.2f}s first launch {time.time() - t2:.2f}s", flush=True)
            return out
        _run_compiled(self.launcher(cfg), *args, specialization_key=cfg)
        return out

    __call__ = forward

    def phase_stamps(self) -> torch.Tensor:
        """Debug (MEGA_TS=1): [NCTA, TS_N] stamps of the last launch, us from each CTA's start."""
        ts = self.ctrl[CTRL_INTS:].view(torch.int64).view(-1, TS_N).cpu()
        ts = ts[: int((ts[:, 0] != 0).sum())]
        # each CTA from its own start: the steady counter is per XCD (offsets of ms)
        return (ts - ts[:, :1]).double() / 100.0

    def forward_ar(self, x, topk_weights, topk_ids, out=None, cfg: LaunchCfg | None = None):
        """AR mode: x [T, H], topk_* [T, topk] replicated on every rank -> y [T, H]
        replicated (the TP layer's output), as MoE + all-reduce. T <= tp * max_local_tokens."""
        T = int(x.shape[0])
        if T % self.tp:
            raise ValueError(f"{T} tokens: a multiple of tp={self.tp} expected")
        if T > self.mmax * self.tp:
            raise ValueError(f"{T} tokens > tp * max_local_tokens {self.mmax * self.tp}")
        if out is None:
            if getattr(self, "y_ar", None) is None:
                self.y_ar = torch.empty((self.mmax * self.tp, self.H), dtype=torch.bfloat16,
                                        device=self.device)
            out = self.y_ar[:T]
        cfg = cfg or self.cfg_fn(T, self.H, (self.E, self.Ip, self.tp), mode="ar",
                                 **({"sh8": True} if self.sh8 else {}))
        # rs_wt (MEGA_RS_WT=0: off): the rows peers read written through at system scope
        # instead of a system-scope cache writeback before their signal (-10~55 us)
        cfg = dataclasses.replace(cfg, ar=True, rs_pull=False, ag_split=False,
                                  rs_wt=os.environ.get("MEGA_RS_WT", "1") == "1",
                                  ar_two=cfg.ar_two or T > AR_TWO_MIN)
        # with int8 RS partials (>= 4096 tokens), Y2's pulled rows int8 too (MEGA_Y_Q8=0:
        # off) and 4 units a wave in flight: -2~5% (logits_diff ~1.4e-4 vs ~7.6e-5)
        # placement quantizes each token once into its slots (no AG pass, no xq round
        # trip; MEGA_Q_PLACE=0: off): -1~2% at 2048..16384
        if (not cfg.local_hist and not cfg.q_once and not cfg.self_place
                and os.environ.get("MEGA_Q_PLACE", "1") == "1"):
            cfg = dataclasses.replace(cfg, q_place=True)
        # small T: RS partials pushed to every rank as LL items, Y polls locally (no
        # signal / wait; -0.5~6.5 us at 8..64 tokens; MEGA_RS_LL=0: off)
        if (T * self.tp <= LL_TOKENS and not cfg.ar_two and not cfg.rs_q8 and not cfg.y_tdm
                and os.environ.get("MEGA_RS_LL", "1") == "1"):
            cfg = dataclasses.replace(cfg, rs_ll=True)
        if cfg.ar_two and cfg.rs_q8 and os.environ.get("MEGA_Y_Q8", "1") == "1":
            cfg = dataclasses.replace(cfg, y_q8=True, y2_unroll=max(cfg.y2_unroll, 4))
        return self.forward(x, topk_weights, topk_ids, out=out, cfg=cfg, _m_override=True)

    def poll_errors(self) -> int:
        return int(self.ctrl[CT_ERR].item())

    def close(self) -> None:
        self.arena.close()


@dataclasses.dataclass
class _GptOssBucket:
    rows: int
    cfg: LaunchCfg
    scratch: dict
    out: torch.Tensor
    launcher: object
    compiled: object
    proof: ResidencyProof
    weight_signature: tuple
    specialization_key: tuple | None = None
    output_storage: torch.Tensor | None = None


def _tensor_signature(tensor):
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
        tensor.data_ptr(),
    )


def _require_tensor(name, tensor, shape, dtypes, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch tensor")
    if tensor.device != device or tensor.device.type != "cuda":
        raise ValueError(f"{name} must be on launch device {device}")
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} shape {tuple(tensor.shape)} != {tuple(shape)}")
    if tensor.dtype not in dtypes or not tensor.is_contiguous():
        raise ValueError(
            f"{name} must have dtype {dtypes} and contiguous row-major storage"
        )
    if tensor.data_ptr() % min(16, tensor.element_size() * max(1, tensor.numel())):
        raise ValueError(f"{name} has insufficient pointer alignment")


def _compiled_resources(compiled, expected_grid, expected_block):
    """Inspect the code object embedded in the same handle occupancy queries.

    FlyDSL has no public binary accessor. This is the same compiled-artifact
    boundary its AOT cache uses; refuse a changed artifact API instead of
    inferring resources from tile sizes or selecting an unrelated dump file.
    """
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import gpu
    from flydsl.compiler.jit_function import _create_mlir_context

    text = compiled._keepalive._ir_text
    binaries, launches = {}, set()

    def constant(value):
        if value is None:
            return 0
        if getattr(value.owner, "name", None) != "llvm.mlir.constant":
            raise ResourceRefusal(
                "persistent launch dimensions must be compile-time constants"
            )
        return ir.IntegerAttr(value.owner.attributes["value"]).value

    def visit(op):
        if op.name == "gpu.binary":
            objects = ir.ArrayAttr(op.attributes["objects"])
            if len(objects) != 1:
                raise ResourceRefusal(
                    "persistent resource audit requires exactly one compiled image"
                )
            name = ir.StringAttr(op.attributes["sym_name"]).value
            binaries[name] = gpu.ObjectAttr(objects[0]).object
        elif op.name == "gpu.launch_func":
            launch = op.opview
            block = (
                constant(launch.blockSizeX)
                * constant(launch.blockSizeY)
                * constant(launch.blockSizeZ)
            )
            grid = (
                constant(launch.gridSizeX)
                * constant(launch.gridSizeY)
                * constant(launch.gridSizeZ)
            )
            launches.add(
                (
                    *ir.SymbolRefAttr(launch.kernel).value,
                    grid,
                    block,
                    constant(launch.dynamicSharedMemorySize),
                )
            )
        return ir.WalkResult.ADVANCE

    with _create_mlir_context():
        ir.Module.parse(text).operation.walk(visit)
    if len(launches) != 1:
        raise ResourceRefusal(
            f"persistent wrapper must issue one launch, found {len(launches)}"
        )
    module, kernel, grid, block, dynamic = launches.pop()
    if (grid, block) != (expected_grid, expected_block):
        raise ResourceRefusal(
            "compiled launch geometry differs from the reviewed resident grid"
        )
    return CompiledResources.from_code_object(binaries[module], kernel, block, dynamic)


class GptOssMegaMoEEngine:
    """Static-FP8 local TP partials with prebuilt, resource-qualified launches.

    SGLang creates this object only when its MoE flag is enabled. The caller
    agrees supported graph buckets across ranks before capture. A prepared
    bucket owns its scratch and device epoch for the entire graph lifetime;
    use separate engines for concurrent streams.
    """

    _WEIGHT_NAMES = (
        "w13",
        "w13_scale",
        "w2",
        "w2_scale",
        "w13_bias",
        "w2_bias",
        "a13_scale",
        "a2_scale",
    )
    _SCRATCH_NAMES = (
        "a1",
        "a1s",
        "a2",
        "a2s",
        "route_out",
        "psum",
        "rpos",
        "route_map",
        "ctrl",
        "tcnt",
        "flags",
    )

    def __init__(
        self,
        *,
        w13,
        w13_scale,
        w13_bias,
        w2,
        w2_scale,
        w2_bias,
        a13_scale,
        a2_scale,
        rank,
        row_buckets=(168,),
        enable_overlap=False,
        cta_per_cu=1,
    ):
        if type(rank) is not int or rank not in (0, 1):
            raise ValueError("gpt-oss TP2 rank must be 0 or 1")
        if type(enable_overlap) is not bool:
            raise ValueError("enable_overlap must be a bool")
        if type(cta_per_cu) is not int or cta_per_cu not in (1, 2, 3):
            raise ValueError("cta_per_cu must be 1, 2, or 3")
        buckets = tuple(row_buckets)
        if not buckets or any(
            type(rows) is not int or not 1 <= rows <= 168 for rows in buckets
        ):
            raise ValueError("row_buckets must contain integer widths in [1, 168]")
        if len(set(buckets)) != len(buckets):
            raise ValueError("row_buckets must be distinct")
        self.rank = rank
        self.row_buckets = tuple(sorted(buckets))
        self.enable_overlap = enable_overlap
        self.cta_per_cu = cta_per_cu
        if not isinstance(w13, torch.Tensor):
            raise TypeError("w13 must be a torch tensor")
        self.device = w13.device
        self.weights = (
            w13,
            w13_scale,
            w2,
            w2_scale,
            w13_bias,
            w2_bias,
            a13_scale,
            a2_scale,
        )
        self._prepared = {}
        self.refusal_reasons = {}
        self._failed = False
        self._cache_token = object()
        self._output_buffer = None
        self._output_signature = None
        self._owns_output = False
        self._workspace_allocations = {}
        self._validate_weights()

    def _specialization_key(self, rows, cfg, signature):
        return (
            self._cache_token,
            self.device.index,
            self.rank,
            rows,
            cfg,
            tuple(
                (shape, strides, dtype)
                for shape, strides, dtype, _device, _pointer in signature
            ),
        )

    def _validate_weights(self):
        packed = (torch.uint8,) + tuple(
            getattr(torch, name)
            for name in ("float4_e2m1fn_x2",)
            if hasattr(torch, name)
        )
        scales = (torch.uint8,) + tuple(
            getattr(torch, name) for name in ("float8_e8m0fnu",) if hasattr(torch, name)
        )
        descriptions = (
            ((128, 3072, 1536), packed),
            ((128, 3072, 96), scales),
            ((128, 3072, 768), packed),
            ((128, 3072, 48), scales),
            ((128, 3072), (torch.float32,)),
            ((128, 3072), (torch.float32,)),
        )
        for name, tensor, (shape, dtypes) in zip(
            self._WEIGHT_NAMES, self.weights, descriptions
        ):
            _require_tensor(name, tensor, shape, dtypes, self.device)
        for name, tensor in zip(self._WEIGHT_NAMES[-2:], self.weights[-2:]):
            if tuple(tensor.shape) not in ((), (1,)):
                raise ValueError(f"{name} must be a device FP32 scalar")
            _require_tensor(name, tensor, tensor.shape, (torch.float32,), self.device)

    def _prepare_bucket(self, rows, cfg, n_cu, output_buffer=None):
        import flydsl.compiler as flyc

        from .config import gpt_oss_scratch_shapes
        from .kernel import compile_gpt_oss_mega_moe

        launcher, grid_ctas = compile_gpt_oss_mega_moe(
            bucket_rows=rows, rank=self.rank, n_cu=n_cu, cfg=cfg
        )
        if grid_ctas != n_cu * cfg.cta_per_cu:
            raise ResourceRefusal(
                "factory grid differs from the resident-grid contract"
            )
        # All pointer arguments and the stream are compile placeholders. The
        # shared preload helper guards the first materialization from execution;
        # compiling the same null-pointer specialization retains its fast handle.
        placeholders = tuple(flyc.from_c_void_p(fx.Uint8, 0) for _ in range(24)) + (
            fx.Stream(None),
        )
        _preload_compiled(launcher, *placeholders)
        compiled = flyc.compile(launcher, *placeholders)
        if compiled is None or not callable(
            getattr(compiled, "max_blocks_per_cu", None)
        ):
            raise ResourceRefusal(
                "pinned FlyDSL cannot retain/query a compile-only kernel"
            )
        block = cfg.g1.m_warp * cfg.g1.n_warp * 32
        evidence = _compiled_resources(compiled, grid_ctas, block)
        from aiter.jit.utils.chip_info import get_lds_capacity_bytes

        proof = ResidencyProof(
            evidence,
            self.device.index,
            n_cu,
            get_lds_capacity_bytes("gfx1250"),
            compiled.max_blocks_per_cu(),
            cfg.cta_per_cu,
        )
        shapes = gpt_oss_scratch_shapes(rows, cfg)
        if tuple(shapes["out"]) != (rows, 2880):
            raise ResourceRefusal(
                "scratch manifest does not produce compact TP partial output"
            )
        scratch = {}
        for name in self._SCRATCH_NAMES:
            dtype = (
                torch.uint8
                if name in ("a1", "a1s", "a2", "a2s")
                else torch.bfloat16 if name == "route_out" else torch.int32
            )
            fill = (
                127
                if name in ("a1s", "a2s")
                else (-1 if name in ("rpos", "route_map") else 0)
            )
            scratch[name] = torch.full(
                shapes[name], fill, dtype=dtype, device=self.device
            )
        if output_buffer is None:
            output_buffer = torch.empty(
                (max(self.row_buckets), 2880), dtype=torch.bfloat16, device=self.device
            )
        out = output_buffer if output_buffer.shape[0] == rows else output_buffer[:rows]
        # The shared tensor_shim dispatch uses this exact audited handle. There
        # must be no first-call compiling launch after resource admission.
        signature = tuple(_tensor_signature(t) for t in self.weights)
        key = self._specialization_key(rows, cfg, signature)
        if not hasattr(launcher, "_cf_by_specialization"):
            launcher._cf_by_specialization = {}
        launcher._cf_by_specialization[key] = compiled
        return _GptOssBucket(
            rows,
            cfg,
            scratch,
            out,
            launcher,
            compiled,
            proof,
            signature,
            key,
            output_buffer,
        )

    def prepare(self, output_buffer=None):
        """Build every bucket before warmup/capture; keep A on admission refusal."""
        from aiter.jit.utils.chip_info import get_gfx_runtime

        from .config import gpt_oss_launch_cfg
        from .device import _EXP

        if self._failed:
            raise RuntimeError("a failed persistent engine cannot be prepared again")
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare must run before graph capture")
            if self._prepared:
                if (
                    output_buffer is not None
                    and _tensor_signature(output_buffer) != self._output_signature
                ):
                    raise ValueError(
                        "prepared output storage cannot change across graph lifetimes"
                    )
                return True
            if output_buffer is not None:
                if not isinstance(output_buffer, torch.Tensor):
                    raise TypeError("output_buffer must be a torch tensor")
                if (
                    len(output_buffer.shape) != 2
                    or output_buffer.shape[0] < max(self.row_buckets)
                    or output_buffer.shape[1] != 2880
                ):
                    raise ValueError(
                        "output_buffer must cover every bucket with row pitch 2880"
                    )
                _require_tensor(
                    "output_buffer",
                    output_buffer,
                    output_buffer.shape,
                    (torch.bfloat16,),
                    self.device,
                )
            self.refusal_reasons = {}
            if os.environ.get("MEGA_EXP", "") or _EXP - {"", "nofence"}:
                self.refusal_reasons["setup"] = (
                    "static-FP8 TP requires the normal dependency fences and routing"
                )
                return False
            if get_gfx_runtime() != "gfx1250":
                self.refusal_reasons["setup"] = (
                    "static-FP8 TP persistent mode requires gfx1250"
                )
                return False
            n_cu = int(
                torch.cuda.get_device_properties(self.device).multi_processor_count
            )
            for scale in self.weights[-2:]:
                value = float(scale.item())
                if not 0 < value < float("inf"):
                    self.refusal_reasons["setup"] = (
                        "static FP8 scales must be finite and positive"
                    )
                    return False
            cfg = dataclasses.replace(
                gpt_oss_launch_cfg(),
                cta_per_cu=self.cta_per_cu,
                b_first=self.enable_overlap,
            )
            if not (cfg.local_hist and cfg.df0 and cfg.df1 and cfg.df2) or cfg.ovl:
                self.refusal_reasons["setup"] = (
                    "static-FP8 TP partials require zero grid barriers and tile readiness"
                )
                return False
            pending = {}
            candidate_output = output_buffer
            for rows in self.row_buckets:
                try:
                    pending[rows] = self._prepare_bucket(
                        rows, cfg, n_cu, candidate_output
                    )
                    candidate_output = pending[rows].output_storage
                except (
                    ValueError,
                    TypeError,
                    RuntimeError,
                    AttributeError,
                    ImportError,
                ) as error:
                    self.refusal_reasons[rows] = f"{type(error).__name__}: {error}"
            if self.refusal_reasons:
                return False
            try:
                workspace = self._audit_workspace(
                    pending, candidate_output, output_buffer is None
                )
            except (
                ValueError,
                TypeError,
                RuntimeError,
                AttributeError,
                ImportError,
                KeyError,
            ) as error:
                self.refusal_reasons["workspace"] = f"{type(error).__name__}: {error}"
                return False
            self._prepared = pending
            self._output_buffer = candidate_output
            self._output_signature = _tensor_signature(candidate_output)
            self._owns_output = output_buffer is None
            self._workspace_allocations = workspace
            return True

    def _audit_workspace(self, pending, output_buffer, owns_output):
        # memory_allocated charges the assigned allocator block, which can be
        # larger than a 512-byte-rounded request when a cached block is reused.
        # Match only owned buffer pointers so an unexpected allocation remains
        # visible to the caller's observed-versus-declared no-copy check.
        allocations = {}
        for segment in torch.cuda.memory_snapshot():
            if segment["device"] != self.device.index:
                continue
            address = segment["address"]
            for block in segment["blocks"]:
                if block["state"] == "active_allocated":
                    allocations[block.get("address", address)] = block
                address += block["size"]
        manifest = {}
        seen = set()
        for rows, bucket in pending.items():
            buffers = dict(bucket.scratch)
            if owns_output and rows == max(pending):
                buffers["out"] = output_buffer
            manifest[rows] = {}
            for name, tensor in buffers.items():
                pointer = tensor.data_ptr()
                block = allocations.get(pointer)
                payload = tensor.numel() * tensor.element_size()
                if (
                    block is None
                    or block["size"] < (payload + 511) // 512 * 512
                    or block["requested_size"] != payload
                    or pointer in seen
                ):
                    raise ResourceRefusal(
                        f"cannot audit owned workspace block {rows}/{name}"
                    )
                seen.add(pointer)
                manifest[rows][name] = block["size"]
        return manifest

    def supports(self, rows):
        """Advertise only prebuilt exact widths; failures cannot route back to A."""
        if self._failed:
            raise RuntimeError(
                "persistent launch failed; output and engine are unusable"
            )
        return type(rows) is int and rows in self._prepared

    def forward(self, x, topk_weights, topk_ids, valid_rows, out=None):
        rows = int(x.shape[0])
        if not self.supports(rows):
            raise ValueError(
                f"graph bucket {rows} was not prepared/admitted; caller must select A before launch"
            )
        bucket = self._prepared[rows]
        cache = getattr(bucket.launcher, "_cf_by_specialization", {})
        if cache.get(bucket.specialization_key) is not bucket.compiled:
            raise RuntimeError(
                "prepared compiled handle changed; cannot launch an unaudited specialization"
            )
        current = tuple(_tensor_signature(t) for t in self.weights)
        if current != bucket.weight_signature:
            raise ValueError(
                "bound weights/scales changed metadata or storage after preparation"
            )
        if (
            self._output_buffer is not None
            and _tensor_signature(self._output_buffer) != self._output_signature
        ):
            raise ValueError("prepared output storage changed after graph preparation")
        out = bucket.out if out is None else out
        for name, tensor, shape, dtype in (
            ("x", x, (rows, 2880), torch.bfloat16),
            ("topk_ids", topk_ids, (rows, 4), torch.int32),
            ("topk_weights", topk_weights, (rows, 4), torch.float32),
            ("out", out, (rows, 2880), torch.bfloat16),
        ):
            _require_tensor(name, tensor, shape, (dtype,), self.device)
        if tuple(valid_rows.shape) not in ((), (1,)):
            raise ValueError("valid_rows must be a device int32 scalar")
        _require_tensor(
            "valid_rows", valid_rows, valid_rows.shape, (torch.int32,), self.device
        )
        out_start = out.data_ptr()
        out_end = out_start + out.numel() * out.element_size()
        for tensor in (*self.weights, x, topk_ids, topk_weights, valid_rows):
            start = tensor.data_ptr()
            end = start + tensor.numel() * tensor.element_size()
            if out_start < end and start < out_end:
                raise ValueError("persistent output cannot overlap input storage")
        tensors = (
            *self.weights,
            x,
            topk_ids,
            topk_weights,
            valid_rows,
            out,
            *(bucket.scratch[name] for name in self._SCRATCH_NAMES),
        )
        args = tuple(ptr_arg(tensor) for tensor in tensors) + (
            torch.cuda.current_stream(self.device),
        )
        try:
            _run_compiled(
                bucket.launcher, *args, specialization_key=bucket.specialization_key
            )
        except Exception:
            self._failed = True
            raise
        return out

    __call__ = forward

    def check_errors(self):
        """Synchronize/check sticky device errors eagerly, outside graph capture."""
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "device error polling is not allowed during graph capture"
                )
            for rows, bucket in self._prepared.items():
                if int(bucket.scratch["ctrl"][CT_ERR].item()):
                    self._failed = True
                    raise RuntimeError(
                        f"persistent graph bucket {rows} hit a bounded-wait/device error"
                    )

    def resource_manifest(self):
        return {
            rows: bucket.proof.manifest() for rows, bucket in self._prepared.items()
        }

    def workspace_manifest(self):
        """Declared allocator block bytes for the owned prepared buffers.

        Caller-provided output is excluded. The engine's single default output
        is charged once to its largest bucket; bucket views allocate no storage.
        The eager audit includes oversized cached blocks and is frozen before
        capture. Unknown allocations are excluded so the caller can detect them.
        """
        return {
            rows: sum(buffers.values())
            for rows, buffers in self._workspace_allocations.items()
        }
