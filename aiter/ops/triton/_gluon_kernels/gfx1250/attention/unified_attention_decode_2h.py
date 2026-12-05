# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# opt_weekend BRIEF.md v1 + Amendment1

"""Two-head FP8 decode with KV operands loaded into WMMA registers on gfx1250."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_decode_register_kv_repr = make_kernel_repr(
    "kernel_unified_attention_decode_2h_register_kv",
    [
        "num_query_heads",
        "NUM_SEGMENTS_PER_SEQ",
        "num_warps",
        "num_stages",
        "waves_per_eu",
        "K_WIDTH",
        "K_LOAD_WIDTH",
        "V_LOAD_WIDTH",
        "EARLY_V",
        "SHUFFLED",
        "USE_SINKS",
    ],
)


@gluon.jit(repr=_decode_register_kv_repr)
def kernel_unified_attention_decode_2h_register_kv(
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    q_descale_ptr,
    k_descale_ptr,
    v_descale_ptr,
    num_query_heads: gl.constexpr,
    block_table_stride,
    query_stride_0,
    query_stride_1,
    stride_k_cache_0,
    stride_k_cache_1,
    stride_v_cache_0,
    stride_v_cache_1,
    NUM_SEGMENTS_PER_SEQ: gl.constexpr,
    USE_SINKS: gl.constexpr,
    IS_Q_FP8: gl.constexpr,
    SHUFFLED: gl.constexpr,
    EARLY_V: gl.constexpr,
    K_WIDTH: gl.constexpr,
    K_LOAD_WIDTH: gl.constexpr,
    V_LOAD_WIDTH: gl.constexpr,
):
    gl.static_assert(NUM_SEGMENTS_PER_SEQ > 1)
    gl.static_assert(IS_Q_FP8)
    gl.static_assert(K_WIDTH == 8)
    gl.static_assert(K_LOAD_WIDTH == 8 or K_LOAD_WIDTH == 16)
    gl.static_assert(V_LOAD_WIDTH == 8 or V_LOAD_WIDTH == 16)
    pair_idx = gl.program_id(0)
    seq_idx = gl.program_id(1)
    segm_idx = gl.program_id(2)
    RCP_LN2 = 1.4426950408889634
    qk_scale = scale * RCP_LN2
    seq_len = gl.load(seq_lens_ptr + seq_idx)
    tiles_per_segment = (seq_len + NUM_SEGMENTS_PER_SEQ * 64 - 1) // (
        NUM_SEGMENTS_PER_SEQ * 64
    )
    segm_tile_start = segm_idx * tiles_per_segment
    if segm_tile_start * 64 >= seq_len:
        return
    num_tiles = (seq_len + 63) // 64
    tile_end = gl.minimum(segm_tile_start + tiles_per_segment, num_tiles)

    qk_mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[],
        reg_bases=[],
        instr_shape=[16, 16, 128],
    )
    pv_mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[],
        reg_bases=[],
        instr_shape=[16, 16, 64],
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, K_WIDTH)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, qk_mma, K_WIDTH)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, K_WIDTH)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, K_WIDTH)
    k_load_layout: gl.constexpr = gl.DotOperandLayout(1, qk_mma, K_LOAD_WIDTH)
    v_load_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, V_LOAD_WIDTH)
    q_load_layout: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [1, 1], [1, 0])
    qm = gl.arange(0, 16, layout=gl.SliceLayout(1, q_load_layout))
    qd = gl.arange(0, 128, layout=gl.SliceLayout(0, q_load_layout))
    own = qd[None, :] // 64 == qm[:, None] // 8
    q_off = (
        seq_idx * query_stride_0
        + (pair_idx * 16 + qm[:, None]) * query_stride_1
        + qd[None, :] % 64
    )
    Q = gl.load(query_ptr + q_off, mask=own, other=0.0)
    Q = gl.convert_layout(Q, q_layout)

    row_layout: gl.constexpr = gl.SliceLayout(1, qk_mma)
    offs_m = gl.arange(0, 16, layout=row_layout)
    offs_t = gl.arange(0, 64, layout=gl.SliceLayout(0, qk_mma))
    q_head = pair_idx * 16 + offs_m
    if USE_SINKS:
        if segm_idx == 0:
            M = gl.load(sink_ptr + q_head).to(gl.float32) * RCP_LN2
        else:
            M = gl.full([16], float("-inf"), dtype=gl.float32, layout=row_layout)
    else:
        M = gl.full([16], float("-inf"), dtype=gl.float32, layout=row_layout)
    L = gl.full([16], 1.0, dtype=gl.float32, layout=row_layout)
    acc = gl.zeros([16, 128], dtype=gl.float32, layout=pv_mma)
    if q_descale_ptr is not None:
        qk_scale = qk_scale * gl.load(q_descale_ptr)
    if k_descale_ptr is not None:
        qk_scale = qk_scale * gl.load(k_descale_ptr)
    out_factor = 1.0
    if v_descale_ptr is not None:
        out_factor = gl.load(v_descale_ptr)

    kd = gl.arange(0, 128, layout=gl.SliceLayout(1, k_load_layout))
    kt = gl.arange(0, 64, layout=gl.SliceLayout(0, k_load_layout))
    vt = gl.arange(0, 64, layout=gl.SliceLayout(1, v_load_layout))
    vd = gl.arange(0, 128, layout=gl.SliceLayout(0, v_load_layout))
    if SHUFFLED:
        k_off_page = (
            pair_idx * 8192
            + (kd[:, None] // 16) * 1024
            + kt[None, :] * 16
            + kd[:, None] % 16
        )
        v_off_page = (
            (pair_idx * 2 + vd[None, :] // 64) * 4096
            + (vt[:, None] // 16) * 1024
            + (vd[None, :] % 64) * 16
            + vt[:, None] % 16
        )
    else:
        k_off_page = pair_idx * 128 + kd[:, None] + kt[None, :] * stride_k_cache_1
        v_off_page = pair_idx * 128 + vt[:, None] * stride_v_cache_1 + vd[None, :]
    block_table_offset = seq_idx * block_table_stride
    for j in range(segm_tile_start, tile_end):
        page = gl.load(block_tables_ptr + block_table_offset + j).to(gl.int64)
        K = gl.load(
            key_cache_ptr + page * stride_k_cache_0 + k_off_page,
            cache_modifier=".cg",
        ).to(Q.dtype)
        if EARLY_V:
            V = gl.load(
                value_cache_ptr + page * stride_v_cache_0 + v_off_page,
                cache_modifier=".cg",
            ).to(Q.dtype)
        K = gl.convert_layout(K, k_layout)
        S = qk_scale * gl.amd.gfx1250.wmma(
            Q, K, gl.zeros([16, 64], dtype=gl.float32, layout=qk_mma)
        )
        if (j + 1) * 64 > seq_len:
            S = gl.where((j * 64 + offs_t)[None, :] < seq_len, S, float("-inf"))
        m_j = gl.maximum(M, gl.max(S, axis=1))
        m_j = gl.where(m_j > float("-inf"), m_j, 0.0)
        P = gl.exp2(S - m_j[:, None])
        l_j = gl.sum(P, axis=1)
        alpha = gl.exp2(M - m_j)
        alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))
        acc = acc * alpha_pv[:, None]
        L = L * alpha + l_j
        M = m_j
        if not EARLY_V:
            V = gl.load(
                value_cache_ptr + page * stride_v_cache_0 + v_off_page,
                cache_modifier=".cg",
            ).to(Q.dtype)
        V = gl.convert_layout(V, v_layout)
        P = gl.convert_layout(P.to(V.dtype), p_layout)
        acc = gl.amd.gfx1250.wmma(P, V, acc)

    acc = acc * out_factor
    acc3 = gl.reshape(acc, (16, 2, 64))
    select_layout: gl.constexpr = acc3.type.layout
    sm = gl.arange(0, 16, layout=gl.SliceLayout(1, gl.SliceLayout(2, select_layout)))
    sh = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(2, select_layout)))
    selected = gl.where(sh[None, :, None] == (sm // 8)[:, None, None], acc3, 0.0)
    out = gl.sum(selected, axis=1)
    out_layout: gl.constexpr = out.type.layout
    om = gl.arange(0, 16, layout=gl.SliceLayout(1, out_layout))
    od = gl.arange(0, 64, layout=gl.SliceLayout(0, out_layout))
    out_head = pair_idx * 16 + om
    segm_output_offset = (
        seq_idx.to(gl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * 64)
        + out_head[:, None] * (NUM_SEGMENTS_PER_SEQ * 64)
        + segm_idx * 64
        + od[None, :]
    )
    gl.store(segm_output_ptr + segm_output_offset, out)
    segm_offset = (
        seq_idx.to(gl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + q_head * NUM_SEGMENTS_PER_SEQ
        + segm_idx
    )
    gl.store(segm_max_ptr + segm_offset, M)
    gl.store(segm_expsum_ptr + segm_offset, L)
