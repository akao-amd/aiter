# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton

from aiter.ops.triton._triton_kernels.common.splitk_reduce import (
    _gemm_splitk_reduce_kernel,
)
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a8w8 import (
    _gemm_a8w8_kernel,
    _gemm_a8w8_preshuffle_kernel,
    _get_config,
    _negate_k_tail_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.device_info import get_num_sms, get_num_xcds
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.types import (
    get_scaled_dot_format_string,
    torch_to_triton_dtype,
)

_LOGGER = AiterTritonLogger()

_GLUON_SUPPORTED_ARCHS = ("gfx950", "gfx1250", "gfx1250-strict")
_GLUON_PTPC_ARCHS = ("gfx1250", "gfx1250-strict")


def _scale_stride(scale: torch.Tensor, size: int) -> int:
    assert scale.numel() == size, f"scale has {scale.numel()} elements, expected {size}"
    for dim, extent in enumerate(scale.shape):
        if extent == size:
            return scale.stride(dim)
    return 1


# A weight with a pre-negated K tail changes sign at a multiple of this value. BLOCK_K must divide it.
_NEG_K_ALIGN = 512


def gemm_a8w8_neg_k_start(K: int) -> int:
    """Return the first K column of the negated tail of a pre-negated weight."""
    return (K // 2) // _NEG_K_ALIGN * _NEG_K_ALIGN


def gemm_a8w8_negate_w_k_tail(w: torch.Tensor) -> torch.Tensor:
    """Return a copy of the FP8 weight (N, K) with the sign of its K tail flipped.

    Do this one time for a static weight. Then call gemm_a8w8(..., backend="gluon",
    w_k_tail_negated=True) on gfx1250: the kernel needs no pass over x for each call.
    """
    assert w.dtype == torch.float8_e4m3fn, "w must be FP8 E4M3"
    out = w.clone()
    out.view(torch.uint8)[:, gemm_a8w8_neg_k_start(w.shape[1]) :] ^= 0x80
    return out


def _negate_k_tail(x: torch.Tensor, k0: int) -> torch.Tensor:
    """Return a copy of x with the sign of columns k0.. flipped (FP8 bytes XOR 0x80, as int32 words)."""
    M, K = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    n = M * K // 4
    BLOCK = 4096
    _negate_k_tail_kernel[(triton.cdiv(n, BLOCK),)](
        x.view(torch.int32),
        y.view(torch.int32),
        n,
        K // 4,
        k0 // 4,
        BLOCK=BLOCK,
        num_warps=8,
    )
    return y


_PERSISTENT_LAYOUT_KEYS = (
    "SHARED_LAYOUT_A",
    "SHARED_LAYOUT_B",
    "SHARED_LAYOUT_C",
    "WMMA_LAYOUT",
    "OPERAND_LAYOUT_A",
    "OPERAND_LAYOUT_B",
    "OUT_LAYOUT",
    "SCALE_LAYOUT_A",
    "SCALE_LAYOUT_B",
    "STORE_LAYOUT",
    "STAGE_LAYOUT",
)


def _launch_ptpc_persistent(
    x,
    w,
    c,
    x_scale,
    w_scale,
    bias,
    config,
    layouts,
    num_buffers,
    register_store,
    first_tiles,
):
    """Launch the persistent compute_bound kernel: one cluster per num_ctas CUs walks the tiles."""
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a8w8_ptpc import (
        _gemm_a8w8_ptpc_persistent_kernel,
    )

    M, K = x.shape
    N = w.shape[0]
    BLOCK_M = config["BLOCK_M"]
    BLOCK_N = config["BLOCK_N"]
    num_ctas = config["num_ctas"]
    num_tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    num_cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    grid = min(num_tiles, max(num_cus // num_ctas, 1))
    _gemm_a8w8_ptpc_persistent_kernel[(grid,)](
        x,
        w,
        c,
        x_scale,
        w_scale,
        bias,
        M,
        N,
        K,
        x.stride(0),
        w.stride(0),
        c.stride(0),
        first_tiles,
        num_tiles,
        grid,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=config["BLOCK_K"],
        NUM_BUFFERS=num_buffers,
        NUM_CTAS=num_ctas,
        FUSED_LOAD=config["FUSED_LOAD"],
        REGISTER_STORE=register_store,
        ADD_BIAS=bias is not None,
        B2B_WMMA=config.get("B2B_WMMA", 0),
        SKIP_IDLE_CTAS_M=_ctas_m(config) if config.get("SKIP_IDLE", 0) else 0,
        num_warps=config["num_warps"],
        num_ctas=num_ctas,
        waves_per_eu=config["waves_per_eu"],
        **{k: v for k, v in layouts.items() if k in _PERSISTENT_LAYOUT_KEYS},
    )
    return c


def _split_tail_plan(num_tiles, wave, BLOCK_M, BLOCK_N, min_sub=64, max_split=4):
    """(num_full, split_m, split_n) for the compute_bound split tail, or None.

    num_full is the tile count of the whole waves; the rest (the tail) is split into the most
    sub-tiles (4, else 2, along the longer side; at most max_split) that still fit one wave, with
    no sub-tile side below min_sub."""
    num_full = (num_tiles // wave) * wave
    tail = num_tiles - num_full
    if tail == 0:
        return None
    for split_m, split_n in (
        (2, 2),
        (2, 1) if BLOCK_M >= BLOCK_N else (1, 2),
        (1, 2) if BLOCK_M >= BLOCK_N else (2, 1),
    ):
        if (
            split_m * split_n <= max_split
            and tail * split_m * split_n <= wave
            and BLOCK_M // split_m >= min_sub
            and BLOCK_N // split_n >= min_sub
        ):
            return num_full, split_m, split_n
    return None


def _ctas_m(config):
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp4 import (
        cluster_shape,
    )

    return (
        config["CTAS_M"]
        or cluster_shape(config["num_ctas"], config["BLOCK_M"], config["BLOCK_N"])[0]
    )


def _partial_m_ok(M, config):
    """PARTIAL_M=1 runs a partial last M tile in the persistent kernel only when it ends on a CTA tile
    boundary: other partial tiles spill (up to 134 VGPRs) and run 1.5-1.8x slower."""
    if not config.get("PARTIAL_M", 0):
        return False
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp4 import (
        cluster_shape,
    )

    block_m = config["BLOCK_M"]
    ctas_m = (
        config["CTAS_M"]
        or cluster_shape(config["num_ctas"], block_m, config["BLOCK_N"])[0]
    )
    return (M % block_m) % (block_m // ctas_m) == 0


def _gemm_a8w8_ptpc_gfx1250(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    dtype: torch.dtype,
    y: torch.Tensor | None,
    config: dict | None,
    skip_reduce: bool,
    w_k_tail_negated: bool = False,
    rope_kv: dict | None = None,
) -> torch.Tensor:
    """Launch the gfx1250 Gluon PTPC kernel: x is (M, K) FP8 and w is (N, K) FP8.

    w_k_tail_negated: w comes from gemm_a8w8_negate_w_k_tail.
    rope_kv: the attention QKV-front epilogue (see gemm_a8w8_rope_kv).
    """
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a8w8_ptpc import (
        _KERNEL_MAP,
        _MIN_BUFFERS,
        create_ptpc_layouts,
    )

    M, K = x.shape
    N, _ = w.shape
    assert (
        x.dtype == torch.float8_e4m3fn and w.dtype == torch.float8_e4m3fn
    ), "The gfx1250 Gluon kernel supports FP8 E4M3 inputs only"
    assert x.stride(1) == 1 and w.stride(1) == 1, "x and w must be contiguous along K"

    if config is None:
        config, _ = get_gemm_config("GEMM-A8W8-PTPC", M, N, K, backend="gluon")
    if bias is not None and config["NUM_KSUB"] == 2 and config["BLOCK_K"] == 256:
        config = dict(
            config,
            kernel_type="compute_bound",
            BLOCK_K=128,
            NUM_BUFFERS=3,
            NUM_KSUB=1,
            FUSED_LOAD=0,
        )
    if rope_kv is not None:
        # The epilogue works on the single-CTA LDS C tile of the full K: TDM store, no split-K, no split tail.
        config = dict(config, REGISTER_STORE=0, NUM_KSPLIT=1, SPLIT_TAIL=0, num_ctas=1, CTAS_M=0)
        if config["kernel_type"] == "compute_bound_persistent":
            config["kernel_type"] = "compute_bound"
    kernel_type = config["kernel_type"]
    assert (
        kernel_type in _KERNEL_MAP
    ), f"Unknown kernel_type '{kernel_type}', must be one of {list(_KERNEL_MAP)}"

    BLOCK_M = config["BLOCK_M"]
    BLOCK_N = config["BLOCK_N"]
    BLOCK_K = config["BLOCK_K"]
    num_warps = config["num_warps"]
    num_ctas = config["num_ctas"]
    register_store = config["REGISTER_STORE"]
    k_stages = triton.cdiv(K, BLOCK_K)
    num_ksplit_cfg = 1 if w_k_tail_negated else max(config["NUM_KSPLIT"], 1)
    stages_per_split = triton.cdiv(k_stages, num_ksplit_cfg)
    splitk_block_size = stages_per_split * BLOCK_K
    num_ksplit = triton.cdiv(K, splitk_block_size)
    if num_ksplit == 1:
        splitk_block_size = 0

    num_buffers = min(config["NUM_BUFFERS"], stages_per_split)
    first_tiles = k_stages
    if w_k_tail_negated:
        k0 = gemm_a8w8_neg_k_start(K)
        assert (
            k0 % BLOCK_K == 0
        ), f"BLOCK_K={BLOCK_K} must divide the sign change column {k0} of the weight"
        first_tiles = k0 // BLOCK_K
        in_flight = k_stages - first_tiles
        if kernel_type == "bandwidth_bound":
            in_flight += 1
        num_buffers = min(num_buffers, in_flight)
    if num_buffers < _MIN_BUFFERS[kernel_type]:
        _LOGGER.warning(
            "GEMM_A8W8 [gluon/gfx1250]: kernel_type='%s' needs NUM_BUFFERS>=%s "
            "but K=%s, BLOCK_K=%s gives %s; uses kernel_type='bandwidth_bound'.",
            kernel_type,
            _MIN_BUFFERS[kernel_type],
            K,
            BLOCK_K,
            num_buffers,
        )
        kernel_type = "bandwidth_bound"
    if register_store in (2, 3) and (kernel_type == "sliced_k" or num_ksplit > 1):
        register_store = 1

    neg_in_memory = w_k_tail_negated or (
        config["PRE_NEG"] and num_ksplit == 1 and K % 4 == 0
    )
    num_ksub = config["NUM_KSUB"]
    if (
        kernel_type in ("compute_bound", "compute_bound_persistent")
        and not neg_in_memory
    ):
        num_ksub = 1
    if kernel_type == "compute_bound_persistent" and not (
        (M % BLOCK_M == 0 or _partial_m_ok(M, config))
        and num_ctas > 1
        and num_ksplit == 1
        and num_ksub == 2
        and _scale_stride(x_scale, M) == 1
        and _scale_stride(w_scale, N) == 1
        and (bias is None or _scale_stride(bias, N) == 1)
        and (y is None or y.stride(1) == 1)
    ):
        kernel_type = "compute_bound"

    if num_ksplit > 1:
        c = torch.empty((num_ksplit, M, N), dtype=torch.float32, device=x.device)
    else:
        c = y if y is not None else torch.empty((M, N), dtype=dtype, device=x.device)

    layouts = create_ptpc_layouts(
        kernel_type,
        num_warps,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_ctas,
        config["WARPS_N"],
        register_store,
        config["CTAS_M"],
    )
    if w_k_tail_negated:
        layouts = dict(layouts, NEG_WORDS=0)
    elif config["PRE_NEG"] and num_ksplit == 1 and K % 4 == 0:
        k_tiles = triton.cdiv(K, BLOCK_K)
        in_flight = num_buffers - 1 if kernel_type == "bandwidth_bound" else num_buffers
        num_first = max(min(k_tiles // 2, k_tiles - in_flight), 0)
        x = _negate_k_tail(x, min(num_first * BLOCK_K, K))
        layouts = dict(
            layouts, NEG_WORDS=0
        )  # create_ptpc_layouts is cached: do not mutate its dict
    _LOGGER.info(
        "GEMM_A8W8 [gluon/gfx1250]: x=%s w=%s kernel=%s",
        tuple(x.shape),
        tuple(w.shape),
        kernel_type,
    )

    x_scale_stride = _scale_stride(x_scale, M)
    w_scale_stride = _scale_stride(w_scale, N)
    if kernel_type == "compute_bound_persistent":
        return _launch_ptpc_persistent(
            x,
            w,
            c,
            x_scale,
            w_scale,
            bias,
            config,
            layouts,
            num_buffers,
            register_store,
            min(k_stages // 2, first_tiles),
        )
    if kernel_type == "bandwidth_bound":
        variant_args = {"NUM_KSUB": config["NUM_KSUB"]}
    else:
        variant_args = {
            "SLICED_K": kernel_type == "sliced_k",
            "NUM_KSUB": num_ksub if kernel_type == "compute_bound" else 1,
            "B2B_WMMA": config.get("B2B_WMMA", 0),
        }
    xcd_remap = config.get("XCD_REMAP", 0) if num_ctas == 1 else 0
    if xcd_remap:
        variant_args["XCD_REMAP"] = xcd_remap
    grid_2d = (
        num_ctas == 1
        and num_ksplit == 1
        and config["GROUP_SIZE_M"] == 0
        and not xcd_remap
        and not config.get("SPLIT_TAIL", 0)
    )
    if grid_2d:
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    else:
        grid = (num_ksplit * triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)

    def launch(grid, block_m, block_n, lay, extra):
        _KERNEL_MAP[kernel_type][grid](
            x,
            w,
            c,
            x_scale,
            w_scale,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            c.stride(-2),
            c.stride(-1),
            c.stride(0) if num_ksplit > 1 else 0,
            x_scale_stride,
            w_scale_stride,
            bias,
            _scale_stride(bias, N) if bias is not None else 0,
            first_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=BLOCK_K,
            NUM_BUFFERS=num_buffers,
            NUM_CTAS=num_ctas,
            GROUP_SIZE_M=config["GROUP_SIZE_M"],
            FUSED_LOAD=config["FUSED_LOAD"] if num_warps >= 2 else 0,
            REGISTER_STORE=register_store,
            ADD_BIAS=bias is not None and num_ksplit == 1,
            NUM_KSPLIT=num_ksplit,
            SPLITK_BLOCK_SIZE=splitk_block_size,
            SCALE_TDM=(
                config["SCALE_TDM"]
                if num_ksplit == 1 and x_scale_stride == 1 and w_scale_stride == 1
                else 0
            ),
            GRID_2D=grid_2d,
            **variant_args,
            **extra,
            num_warps=num_warps,
            num_ctas=num_ctas,
            waves_per_eu=config["waves_per_eu"],
            **lay,
        )

    # Split tail ("SPLIT_TAIL": 1): the tiles past the last whole wave (TAIL_WGS_PER_CU workgroups
    # per CU) are cut into 2 or 4 sub-tiles over the full K and run by a second launch, so the
    # ragged last wave runs on more CUs. One launch with both tile sizes made the full-tile
    # epilogue spill (60 VGPRs at 1016 of 1024) and ran slower.
    tail = None
    if (
        kernel_type == "compute_bound"
        and config.get("SPLIT_TAIL", 0)
        and num_ctas == 1
        and num_ksplit == 1
    ):
        tail = _split_tail_plan(
            grid[0],
            get_num_sms() * config.get("TAIL_WGS_PER_CU", 1),
            BLOCK_M,
            BLOCK_N,
            max_split=config.get("TAIL_SPLIT_MAX", 4),
        )
    if tail is None:
        launch(
            grid,
            BLOCK_M,
            BLOCK_N,
            layouts,
            {} if rope_kv is None else _rope_kv_kernel_args(rope_kv, M, N, BLOCK_M, BLOCK_N, num_warps),
        )
    else:
        num_full, split_m, split_n = tail
        if num_full:
            launch((num_full,), BLOCK_M, BLOCK_N, layouts, {})
        sub = create_ptpc_layouts(
            kernel_type,
            num_warps,
            BLOCK_M // split_m,
            BLOCK_N // split_n,
            BLOCK_K,
            1,
            config["WARPS_N"],
            register_store,
            config["CTAS_M"],
        )
        if layouts["NEG_WORDS"] == 0:
            sub = dict(sub, NEG_WORDS=0)
        launch(
            ((grid[0] - num_full) * split_m * split_n,),
            BLOCK_M // split_m,
            BLOCK_N // split_n,
            sub,
            {"TAIL_SPLIT_M": split_m, "TAIL_SPLIT_N": split_n, "NUM_FULL": num_full},
        )

    if num_ksplit == 1 or skip_reduce:
        return c
    if y is None:
        y = torch.empty((M, N), dtype=dtype, device=x.device)
    REDUCE_BLOCK = 32
    _gemm_splitk_reduce_kernel[
        (triton.cdiv(M, REDUCE_BLOCK), triton.cdiv(N, REDUCE_BLOCK))
    ](
        c,
        y,
        bias,
        M,
        N,
        c.stride(0),
        c.stride(1),
        c.stride(2),
        y.stride(0),
        y.stride(1),
        BLOCK_SIZE_M=REDUCE_BLOCK,
        BLOCK_SIZE_N=REDUCE_BLOCK,
        ACTUAL_KSPLIT=num_ksplit,
        MAX_KSPLIT=triton.next_power_of_2(num_ksplit),
        ADD_BIAS=bias is not None,
        activation="",
        use_activation=False,
        KERNEL_NAME="_gemm_a8w8_ptpc_reduce_kernel",
    )
    return y


def _rope_kv_kernel_args(r: dict, M: int, N: int, block_m: int, block_n: int, num_warps: int) -> dict:
    from triton.experimental.gluon import language as gl

    q_size, kv_size, d = r["q_size"], r["kv_size"], r["head_dim"]
    kc, vc, q_out, cos_sin = r["key_cache"], r["value_cache"], r["q_out"], r["cos_sin"]
    assert N == q_size + 2 * kv_size, (N, q_size, kv_size)
    assert block_n % d == 0 and q_size % block_n == 0 and kv_size % block_n == 0, (
        "ROPE_KV needs whole heads of exactly one of q / k / v per BLOCK_N tile",
        block_n,
        q_size,
        kv_size,
        d,
    )
    assert d % 2 == 0 and (d // 2) % 32 == 0, "ROPE_KV layout takes head_dim / 2 in multiples of 32"
    assert (
        cos_sin.dtype == torch.float32 and cos_sin.stride(1) == 1 and cos_sin.shape[1] == d
    ), "NeoX table [max_pos, head_dim] fp32: head_dim / 2 cos then head_dim / 2 sin"
    assert q_out.dim() == 2 and q_out.shape[0] >= M and q_out.shape[1] == q_size and q_out.stride(1) == 1
    page = kc.shape[1]
    for c in (kc, vc):
        assert (
            c.dim() == 4 and c.shape[1] == page and c.shape[3] == d and c.stride(3) == 1
        ), "KV cache [pages, page_size, kv_heads, head_dim] with unit head_dim stride"
    for t in (r["k_scale"], r["v_scale"]):
        assert torch.is_tensor(t) and t.numel() == 1 and t.dtype == torch.float32
    swa = r.get("swa_slot_mapping")
    # 4 consecutive d per thread; a warp covers 4 rows x 32 columns (one half head)
    layout = gl.BlockedLayout([1, 4], [4, 8], [num_warps, 1], [1, 0])
    return dict(
        pos_ptr=r["positions"],
        cos_sin_ptr=cos_sin,
        slot_ptr=r["slot_mapping"],
        swa_slot_ptr=swa,
        q_out_ptr=q_out,
        key_cache_ptr=kc,
        value_cache_ptr=vc,
        k_scale_ptr=r["k_scale"],
        v_scale_ptr=r["v_scale"],
        stride_cs=cos_sin.stride(0),
        stride_qo=q_out.stride(0),
        stride_kc_page=kc.stride(0),
        stride_kc_tok=kc.stride(1),
        stride_kc_head=kc.stride(2),
        stride_vc_page=vc.stride(0),
        stride_vc_tok=vc.stride(1),
        stride_vc_head=vc.stride(2),
        ROPE_KV=True,
        Q_SIZE=q_size,
        KV_SIZE=kv_size,
        HEAD_DIM=d,
        PAGE_SIZE=page,
        HAS_SWA=swa is not None,
        WRITE_K_OUT=r.get("write_k_out", False),
        ROPE_LAYOUT=layout,
    )


def gemm_a8w8_rope_kv(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    q_out: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    swa_slot_mapping: torch.Tensor | None = None,
    write_k_out: bool = False,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    w_k_tail_negated: bool = False,
) -> torch.Tensor:
    """gfx1250 attention QKV front in one launch: qkv = gemm_a8w8(x, w, backend="gluon") as BF16
    [M, q_size + 2 * kv_size], then NeoX RoPE on q and k from the rounded qkv tile, q -> q_out [M, q_size] (FP8
    saturating, or BF16), k / k_scale and v / v_scale -> the paged [pages, page_size, kv_heads, head_dim] KV cache at
    slot_mapping (negative slots skipped; swa_slot_mapping re-maps them for a sliding-window pool). write_k_out
    also leaves the rotated k in qkv. Same values as gemm_a8w8 followed by the fused RoPE + KV-cache kernel.
    Returns qkv."""
    assert get_arch() in _GLUON_PTPC_ARCHS, "gemm_a8w8_rope_kv is the gfx1250 Gluon PTPC path"
    return _gemm_a8w8_ptpc_gfx1250(
        x,
        w,
        x_scale,
        w_scale,
        bias,
        torch.bfloat16,
        y,
        config,
        False,
        w_k_tail_negated,
        rope_kv=dict(
            positions=positions,
            cos_sin=cos_sin,
            q_size=q_size,
            kv_size=kv_size,
            head_dim=head_dim,
            q_out=q_out,
            key_cache=key_cache,
            value_cache=value_cache,
            slot_mapping=slot_mapping,
            k_scale=k_scale,
            v_scale=v_scale,
            swa_slot_mapping=swa_slot_mapping,
            write_k_out=write_k_out,
        ),
    )


def gemm_a8w8(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: float | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    backend: str = "triton",
    w_k_tail_negated: bool = False,
):
    """
    Computes 8 bit matrix multiplication Y = (X @ W^T) * (x_scale * w_scale) with optional bias.
    INT8 inputs are scaled back to higher precision using per-tensor scale factors.

    Args:
        x (torch.Tensor): Input matrix with shape (M, K).
        w (torch.Tensor): Weight matrix with shape (N, K), internally transposed.
        x_scale (torch.Tensor): Scale factor for x with shape (M, 1) or (M,).
        w_scale (torch.Tensor): Scale factor for w with shape (1, N) or (N,).
        bias (Optional[torch.Tensor]): Bias vector with shape (N,).
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters (BLOCK_SIZE_M, BLOCK_SIZE_N,
            BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT, SPLITK_BLOCK_SIZE).
        skip_reduce (Optional[bool]): Skip reduction of split-K partial results.
            Enables kernel fusion with downstream operations (FP8/FP4 quantization,
            RMSNorm). Returns shape (NUM_KSPLIT, M, N) instead of (M, N).
        backend (str): "triton" (default) or "gluon". On gfx1250 the gluon backend
            runs the PTPC kernel. Its limits are: FP8 E4M3 inputs, and x and w
            contiguous along K. N can be any size. Use "gluon_dense" for the
            gfx1250 bandwidth-bound dense kernel without split-K.
        w_k_tail_negated (bool): w comes from gemm_a8w8_negate_w_k_tail. Only for the
            gluon backend on gfx1250. The kernel then needs no pass over x for the
            FP8 WMMA truncation fix.

    Returns:
        torch.Tensor: Output with shape (M, N) or (NUM_KSPLIT, M, N) if skip_reduce=True.
    """

    _LOGGER.info(
        "GEMM_A8W8: x=%s w=%s x_scale=%s w_scale=%s",
        tuple(x.shape),
        tuple(w.shape),
        tuple(x_scale.shape),
        tuple(w_scale.shape),
    )

    assert x.shape[1] == w.shape[1], "Incompatible dimensions!!!"

    M, K = x.shape
    N, K = w.shape

    assert backend in (
        "triton",
        "gluon",
        "gluon_dense",
    ), f"Unknown backend '{backend}'"

    if backend == "gluon_dense":
        assert get_arch() in _GLUON_PTPC_ARCHS, "gluon_dense requires gfx1250"
        assert not skip_reduce, "gluon_dense has no split-K"
        assert not w_k_tail_negated, "gluon_dense requires an unmodified weight"
        return _gemm_a8w8_gluon_gfx1250(x, w, x_scale, w_scale, bias, dtype, y, config)

    if backend == "gluon":
        assert (
            get_arch() in _GLUON_SUPPORTED_ARCHS
        ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"
        assert x.dtype == w.dtype, "Input types must be the same"
        if get_arch() in _GLUON_PTPC_ARCHS:
            return _gemm_a8w8_ptpc_gfx1250(
                x,
                w,
                x_scale,
                w_scale,
                bias,
                dtype,
                y,
                config,
                skip_reduce,
                w_k_tail_negated,
            )
    assert not w_k_tail_negated, "w_k_tail_negated needs the gluon backend on gfx1250"

    w = w.T

    if config is None:
        if backend == "gluon":
            config, _ = get_gemm_config("GEMM-A8W8", M, N, K, backend="gluon")
        else:
            config, _ = _get_config(M, N, K)

    if y is None and (config.get("NUM_KSPLIT", 1) == 1 or not skip_reduce):
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    if backend == "gluon":
        from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_a8w8 import (
            _gemm_a8w8_kernel as _gluon_gemm_a8w8_kernel,
        )

        _LOGGER.info(
            "GEMM_A8W8 [gluon/%s]: x=%s w=%s",
            get_arch(),
            tuple(x.shape),
            tuple(w.shape),
        )

        fp8_format = (
            None
            if x.dtype == torch.int8
            else get_scaled_dot_format_string(torch_to_triton_dtype[x.dtype])
        )
        grid = (
            triton.cdiv(M, config["BLOCK_SIZE_M"])
            * triton.cdiv(N, config["BLOCK_SIZE_N"]),
        )
        _gluon_gemm_a8w8_kernel[grid](
            x,
            w,
            x_scale,
            w_scale,
            bias,
            y,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            y.stride(0),
            y.stride(1),
            bias is not None,
            NUM_XCDS=get_num_xcds(),
            NUM_WARPS=config["num_warps"],
            **config,
            FP8_FORMAT=fp8_format,
        )
        return y

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N),
            dtype=torch.float32,
            device=y.device if y is not None else x.device,
        )
    else:
        y_pp = None

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )
    _gemm_a8w8_kernel[grid](
        x,
        w,
        x_scale,
        w_scale,
        bias,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
        y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
        y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
        (bias is not None) and (config["NUM_KSPLIT"] == 1),
        **config,
        NUM_XCDS=get_num_xcds(),
    )

    if config["NUM_KSPLIT"] > 1:
        if skip_reduce:
            return y_pp

        REDUCE_BLOCK_SIZE_M = 32
        REDUCE_BLOCK_SIZE_N = 32
        ACTUAL_KSPLIT = triton.cdiv(K, config["SPLITK_BLOCK_SIZE"])

        grid_reduce = (
            triton.cdiv(M, REDUCE_BLOCK_SIZE_M),
            triton.cdiv(N, REDUCE_BLOCK_SIZE_N),
        )
        _gemm_splitk_reduce_kernel[grid_reduce](
            y_pp,
            y,
            bias,
            M,
            N,
            y_pp.stride(0),
            y_pp.stride(1),
            y_pp.stride(2),
            y.stride(0),
            y.stride(1),
            BLOCK_SIZE_M=REDUCE_BLOCK_SIZE_M,
            BLOCK_SIZE_N=REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT=ACTUAL_KSPLIT,
            MAX_KSPLIT=triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=bias is not None,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_a8w8_reduce_kernel",
        )

    return y


def _gemm_a8w8_gluon_gfx1250(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    dtype: torch.dtype,
    y: torch.Tensor | None,
    config: dict | None,
) -> torch.Tensor:
    """gfx1250 FP8 ptpc GEMM: e4m3 x [M, K] and w [N, K] (unit K stride, 16-byte row strides), fp32 x_scale with
    M elements and w_scale with N elements, bias [N] added in the epilogue. Any K: the last K tile is zero-filled.
    """
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a8w8 import (
        WMMA_K_FP8,
        _gemm_a8w8_gfx1250_bandwidth_bound_kernel,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
        create_shared_layouts,
        create_wmma_layouts,
    )

    M, K = x.shape
    N = w.shape[0]
    assert (
        x.dtype == w.dtype == torch.float8_e4m3fn
    ), f"gfx1250 gluon gemm_a8w8 takes e4m3fn x and w, got {x.dtype} and {w.dtype}"
    assert x.stride(1) == 1 and w.stride(1) == 1, "x and w need unit K stride"
    assert (
        x.stride(0) % 16 == 0 and w.stride(0) % 16 == 0
    ), "TDM needs 16-byte row strides"
    for name, t, n in (("x_scale", x_scale, M), ("w_scale", w_scale, N)):
        assert (
            t.dtype == torch.float32 and t.numel() == n and t.is_contiguous()
        ), f"{name} must be contiguous fp32 with {n} elements, got {t.dtype} {tuple(t.shape)}"
    assert bias is None or (bias.numel() == N and bias.is_contiguous())
    if y is None:
        y = torch.empty((M, N), dtype=dtype, device=x.device)
    assert y.shape == (M, N) and y.stride(1) == 1
    if M == 0:
        return y
    if config is None:
        config, _ = get_gemm_config("GEMM-A8W8", M, N, K, backend="gluon")
    block_m, block_n, block_k = config["BLOCK_M"], config["BLOCK_N"], config["BLOCK_K"]
    assert block_k % WMMA_K_FP8 == 0, f"BLOCK_K must be a multiple of {WMMA_K_FP8}"
    num_buffers = max(1, min(config["NUM_BUFFERS"], triton.cdiv(K, block_k)))
    wmma_layout, operand_a, operand_b = create_wmma_layouts(
        config["num_warps"], instr_k=WMMA_K_FP8
    )
    # TN: x [M, K] and w [N, K] are both K-contiguous; 8-bit elements size the TDM pad interval.
    shared_a, shared_b = create_shared_layouts(block_m, block_n, block_k, "TN", 8)
    _LOGGER.info("GEMM_A8W8 [gluon/gfx1250]: x=%s w=%s", tuple(x.shape), tuple(w.shape))
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _gemm_a8w8_gfx1250_bandwidth_bound_kernel[grid](
        x,
        w,
        y,
        x_scale,
        w_scale,
        bias,
        M,
        N,
        K,
        x.stride(0),
        w.stride(0),
        y.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_BUFFERS=num_buffers,
        SHARED_LAYOUT_A=shared_a,
        SHARED_LAYOUT_B=shared_b,
        WMMA_LAYOUT=wmma_layout,
        OPERAND_LAYOUT_A=operand_a,
        OPERAND_LAYOUT_B=operand_b,
        ADD_BIAS=bias is not None,
        num_warps=config["num_warps"],
        waves_per_eu=config["waves_per_eu"],
    )
    return y


def gemm_a8w8_preshuffle(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: float | None = torch.bfloat16,
    y: torch.Tensor | None = None,
    config: dict | None = None,
    skip_reduce: bool | None = False,
    backend: str = "triton",
):
    """
    Computes 8 bit matrix multiplication Y = (X @ W^T) * (x_scale * w_scale) with optional bias,
    taking weights in a pre-shuffled layout for better memory access.

    Args:
        x (torch.Tensor): INT8/FP8 input matrix with shape (M, K).
        w (torch.Tensor): INT8/FP8 weight matrix pre-shuffled to (N*16, K//16),
            internally transposed.
        x_scale (torch.Tensor): Scale factor for x with shape (M, 1) or (M,).
        w_scale (torch.Tensor): Scale factor for w with shape (1, N) or (N,).
        bias (Optional[torch.Tensor]): Bias vector with shape (N,).
        dtype (Optional[torch.dtype]): Output datatype (BF16 or FP16).
        y (Optional[torch.Tensor]): Pre-allocated output tensor with shape (M, N).
        config (Optional[dict]): Kernel tuning parameters (BLOCK_SIZE_M, BLOCK_SIZE_N,
            BLOCK_SIZE_K, GROUP_SIZE_M, NUM_KSPLIT, SPLITK_BLOCK_SIZE).
        skip_reduce (Optional[bool]): Skip reduction of split-K partial results.
            Enables kernel fusion with downstream operations (FP8/FP4 quantization,
            RMSNorm). Returns shape (NUM_KSPLIT, M, N) instead of (M, N).
        backend (str): "triton" (default) or "gluon".

    Returns:
        torch.Tensor: Output with shape (M, N) or (NUM_KSPLIT, M, N) if skip_reduce=True.
    """

    _LOGGER.info(
        "GEMM_A8W8 PRESHUFFLE: x=%s w=%s x_scale=%s w_scale=%s",
        tuple(x.shape),
        tuple(w.shape),
        tuple(x_scale.shape),
        tuple(w_scale.shape),
    )

    M, K = x.shape
    N, K = w.shape
    N = N * 16
    K = K // 16

    assert x.shape[1] == K, "Incompatible dimensions!!!"
    assert K % 32 == 0, "K must be a multiple of 32 for preshuffled weights"

    assert backend in (
        "triton",
        "gluon",
    ), f"Unknown backend '{backend}', must be 'triton' or 'gluon'"

    if backend == "gluon":
        assert (
            get_arch() in _GLUON_SUPPORTED_ARCHS
        ), f"Gluon backend requires one of {_GLUON_SUPPORTED_ARCHS}, got '{get_arch()}'"
        assert x.dtype == w.dtype, "Input types must be the same"

    if config is None:
        if backend == "gluon":
            config, _ = get_gemm_config("GEMM-A8W8", M, N, K, backend="gluon")
        else:
            config, _ = _get_config(M, N, K, shuffle=True)

    if y is None and (config.get("NUM_KSPLIT", 1) == 1 or not skip_reduce):
        y = torch.empty((M, N), dtype=dtype, device=x.device)

    if backend == "gluon":
        assert (
            K % config["BLOCK_SIZE_K"] == 0
        ), "K must be multiple of BLOCK_SIZE_K for preshuffling"

        from aiter.ops.triton._gluon_kernels.gfx950.gemm.basic.gemm_a8w8 import (
            _gemm_a8w8_preshuffled_kernel as _gluon_gemm_a8w8_preshuffled_kernel,
        )

        _LOGGER.info(
            "GEMM_A8W8 PRESHUFFLE [gluon/%s]: x=%s w=%s",
            get_arch(),
            tuple(x.shape),
            tuple(w.shape),
        )

        fp8_format = (
            None
            if x.dtype == torch.int8
            else get_scaled_dot_format_string(torch_to_triton_dtype[x.dtype])
        )
        grid = (
            triton.cdiv(M, config["BLOCK_SIZE_M"])
            * triton.cdiv(N, config["BLOCK_SIZE_N"]),
        )
        _gluon_gemm_a8w8_preshuffled_kernel[grid](
            x,
            w,
            x_scale,
            w_scale,
            bias,
            y,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            y.stride(0),
            y.stride(1),
            bias is not None,
            NUM_XCDS=get_num_xcds(),
            NUM_WARPS=config["num_warps"],
            **config,
            FP8_FORMAT=fp8_format,
        )
        return y

    if config["NUM_KSPLIT"] > 1:
        y_pp = torch.empty(
            (config["NUM_KSPLIT"], M, N),
            dtype=torch.float32,
            device=y.device if y is not None else x.device,
        )
    else:
        y_pp = None

    grid = lambda META: (
        (
            META["NUM_KSPLIT"]
            * triton.cdiv(M, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"])
        ),
    )
    _gemm_a8w8_preshuffle_kernel[grid](
        x,
        w,
        x_scale,
        w_scale,
        bias,
        y if config["NUM_KSPLIT"] == 1 else y_pp,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        0 if config["NUM_KSPLIT"] == 1 else y_pp.stride(0),
        y.stride(0) if config["NUM_KSPLIT"] == 1 else y_pp.stride(1),
        y.stride(1) if config["NUM_KSPLIT"] == 1 else y_pp.stride(2),
        (bias is not None) and (config["NUM_KSPLIT"] == 1),
        **config,
        NUM_XCDS=get_num_xcds(),
    )

    if config["NUM_KSPLIT"] > 1:
        if skip_reduce:
            return y_pp

        REDUCE_BLOCK_SIZE_M = 32
        REDUCE_BLOCK_SIZE_N = 32
        ACTUAL_KSPLIT = triton.cdiv(K, config["SPLITK_BLOCK_SIZE"])

        grid_reduce = (
            triton.cdiv(M, REDUCE_BLOCK_SIZE_M),
            triton.cdiv(N, REDUCE_BLOCK_SIZE_N),
        )
        _gemm_splitk_reduce_kernel[grid_reduce](
            y_pp,
            y,
            bias,
            M,
            N,
            y_pp.stride(0),
            y_pp.stride(1),
            y_pp.stride(2),
            y.stride(0),
            y.stride(1),
            BLOCK_SIZE_M=REDUCE_BLOCK_SIZE_M,
            BLOCK_SIZE_N=REDUCE_BLOCK_SIZE_N,
            ACTUAL_KSPLIT=ACTUAL_KSPLIT,
            MAX_KSPLIT=triton.next_power_of_2(config["NUM_KSPLIT"]),
            ADD_BIAS=bias is not None,
            activation="",
            use_activation=False,
            KERNEL_NAME="_gemm_a8w8_preshuffle_reduce_kernel",
        )

    return y
