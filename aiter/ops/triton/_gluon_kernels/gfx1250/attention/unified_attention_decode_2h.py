# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# opt_weekend BRIEF.md v1 + Amendment1

"""Two-head FP8 decode with page64 TDM loads into LDS on gfx1250."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_decode_tdm_repr = make_kernel_repr(
    "kernel_unified_attention_decode_2h_tdm",
    [
        "num_query_heads",
        "NUM_SEGMENTS_PER_SEQ",
        "NUM_BUFFERS",
        "USE_SINKS",
        "IS_Q_FP8",
        "num_warps",
        "num_stages",
        "waves_per_eu",
    ],
)


@gluon.jit(repr=_decode_tdm_repr)
def kernel_unified_attention_decode_2h_tdm(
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
    num_blocks,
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
    NUM_BUFFERS: gl.constexpr,
):
    gl.static_assert(NUM_SEGMENTS_PER_SEQ > 1)
    gl.static_assert(IS_Q_FP8)
    gl.static_assert(NUM_BUFFERS == 2)
    K_WIDTH: gl.constexpr = 8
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

    block_table_offset = seq_idx * block_table_stride
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        key_cache_ptr,
        [num_blocks * 64, 256],
        [stride_k_cache_1, 1],
        [64, 128],
        shared_layout,
    )
    v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        value_cache_ptr,
        [num_blocks * 64, 256],
        [stride_v_cache_1, 1],
        [64, 128],
        shared_layout,
    )
    k_shared = gl.allocate_shared_memory(
        key_cache_ptr.dtype.element_ty, [NUM_BUFFERS, 64, 128], shared_layout
    )
    v_shared = gl.allocate_shared_memory(
        value_cache_ptr.dtype.element_ty, [NUM_BUFFERS, 64, 128], shared_layout
    )
    first_page = gl.load(block_tables_ptr + block_table_offset + segm_tile_start)
    offsets = [(first_page * 64).to(gl.int32), (pair_idx * 128).to(gl.int32)]
    gl.amd.gfx1250.tdm.async_load(k_desc, offsets, k_shared.index(0))
    gl.amd.gfx1250.tdm.async_load(v_desc, offsets, v_shared.index(0))
    for j in range(segm_tile_start, tile_end):
        slot = ((j - segm_tile_start) % NUM_BUFFERS).to(gl.int32)
        gl.amd.gfx1250.tdm.async_wait(0)
        K = k_shared.index(slot).permute((1, 0)).load(k_layout).to(Q.dtype)
        V = v_shared.index(slot).load(v_layout).to(Q.dtype)
        if j + 1 < tile_end:
            next_page = gl.load(block_tables_ptr + block_table_offset + j + 1)
            next_offsets = [
                (next_page * 64).to(gl.int32),
                (pair_idx * 128).to(gl.int32),
            ]
            next_slot = ((j + 1 - segm_tile_start) % NUM_BUFFERS).to(gl.int32)
            gl.amd.gfx1250.tdm.async_load(
                k_desc, next_offsets, k_shared.index(next_slot)
            )
            gl.amd.gfx1250.tdm.async_load(
                v_desc, next_offsets, v_shared.index(next_slot)
            )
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
