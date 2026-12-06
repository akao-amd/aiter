# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Experimental bench-only two-warp split2 producer; no serving dispatch."""

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.attention.unified_attention import cdiv_fn
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_warp_split_repr = make_kernel_repr(
    "_bench_attention_warp_split2",
    [
        "num_query_heads",
        "NUM_SEGMENTS_PER_SEQ",
        "NUM_OUTPUT_TOKENS",
        "USE_SINKS",
        "IS_Q_FP8",
    ],
)


@triton.jit(repr=_warp_split_repr)
def _kernel_attention_warp_split2(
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
    num_query_heads: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    USE_SINKS: tl.constexpr,
    IS_Q_FP8: tl.constexpr,
    output_ptr,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    out_scale_ptr,
    NUM_OUTPUT_TOKENS: tl.constexpr,
):
    """Compute two stock split domains in one CTA, then merge their outputs."""
    tl.static_assert(num_query_heads == 32)
    tl.static_assert(NUM_OUTPUT_TOKENS >= 0)
    HD: tl.constexpr = 64
    TILE: tl.constexpr = 64
    tl.static_assert(NUM_SEGMENTS_PER_SEQ == 2)
    pair_idx = tl.program_id(0)
    seq_idx = tl.program_id(1)
    if seq_idx >= NUM_OUTPUT_TOKENS:
        return
    segm_idx = tl.arange(0, 2)
    RCP_LN2 = 1.4426950408889634
    qk_scale = scale * RCP_LN2
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE)
    segm_tile_start = segm_idx * tiles_per_segment
    if seq_len == 0:
        empty_m = tl.arange(0, 16)
        empty_d = tl.arange(0, HD)
        empty_offset = (
            seq_idx.to(tl.int64) * output_stride_0
            + (pair_idx * 16 + empty_m[:, None]) * output_stride_1
            + empty_d[None, :]
        )
        empty_max = tl.full([16, 2], float("-inf"), tl.float32)
        empty_overall_max = tl.max(empty_max, axis=1)
        empty_rescale = tl.math.exp2(empty_max - empty_overall_max[:, None])
        empty_expsum = tl.sum(tl.zeros([16, 2], tl.float32) * empty_rescale, axis=1)
        empty_numerator = tl.sum(
            tl.zeros([16, 2, HD], tl.float32) * empty_rescale[:, :, None], axis=1
        )
        empty_result = tl.where(
            empty_expsum[:, None] == 0.0, 0.0, empty_numerator / empty_expsum[:, None]
        )
        if out_scale_ptr is not None:
            empty_result = empty_result * (1.0 / tl.load(out_scale_ptr))
        if output_ptr.dtype.element_ty == tl.float8e4nv:
            empty_result = tl.clamp(empty_result, -448.0, 448.0)
        tl.store(output_ptr + empty_offset, empty_result)
        return
    num_tiles = cdiv_fn(seq_len, TILE)
    full_pairs = tl.minimum(tiles_per_segment, num_tiles - tiles_per_segment)
    offs_m = tl.arange(0, 16)
    offs_d2 = tl.arange(0, 2 * HD)
    offs_t = tl.arange(0, TILE)
    q_head = pair_idx * 16 + offs_m
    own = offs_d2[None, :] // HD == offs_m[:, None] // 8
    q_off = (
        seq_idx * query_stride_0
        + q_head[:, None] * query_stride_1
        + offs_d2[None, :] % HD
    )
    Q = tl.load(query_ptr + q_off, mask=own, other=0.0)
    Q = tl.broadcast_to(Q[None, :, :], [2, 16, 2 * HD])
    if USE_SINKS:
        initial_sink = tl.load(sink_ptr + q_head).to(tl.float32) * RCP_LN2
        M = tl.where(segm_idx[:, None] == 0, initial_sink[None, :], float("-inf"))
    else:
        M = tl.full([2, 16], float("-inf"), dtype=tl.float32)
    L = tl.full([2, 16], 1.0, dtype=tl.float32)
    acc = tl.zeros([2, 16, 2 * HD], dtype=tl.float32)
    if q_descale_ptr is not None:
        qk_scale = qk_scale * tl.load(q_descale_ptr)
    if k_descale_ptr is not None:
        qk_scale = qk_scale * tl.load(k_descale_ptr)
    out_factor: tl.float32 = 1.0
    if v_descale_ptr is not None:
        out_factor = tl.load(v_descale_ptr)
    kv_head0 = pair_idx * 2
    k_off_page = kv_head0 * HD + offs_d2[:, None] + offs_t[None, :] * stride_k_cache_1
    v_off_page = kv_head0 * HD + offs_t[:, None] * stride_v_cache_1 + offs_d2[None, :]
    block_table_offset = seq_idx * block_table_stride
    for local_tile in range(full_pairs):
        j = segm_tile_start + local_tile
        page = tl.load(block_tables_ptr + block_table_offset + j).to(tl.int64)
        K = tl.load(
            key_cache_ptr
            + page[:, None, None] * stride_k_cache_0
            + k_off_page[None, :, :],
            cache_modifier=".cg",
        ).to(Q.dtype)
        V = tl.load(
            value_cache_ptr
            + page[:, None, None] * stride_v_cache_0
            + v_off_page[None, :, :],
            cache_modifier=".cg",
        ).to(Q.dtype)
        S = qk_scale * tl.dot(Q, K)
        if (tiles_per_segment + local_tile + 1) * TILE > seq_len:
            S = tl.where(
                j[:, None, None] * TILE + offs_t[None, None, :] < seq_len,
                S,
                float("-inf"),
            )
        m_j = tl.maximum(M, tl.max(S, axis=2))
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
        P = tl.math.exp2(S - m_j[:, :, None])
        l_j = tl.sum(P, axis=2)
        alpha = tl.math.exp2(M - m_j)
        acc = acc * alpha[:, :, None]
        L = L * alpha + l_j
        M = m_j
        acc = tl.dot(P.to(V.dtype), V, acc=acc)
    if full_pairs < tiles_per_segment:
        local_tile = full_pairs
        j = segm_tile_start + local_tile
        active = j < num_tiles
        page = tl.load(
            block_tables_ptr + block_table_offset + j, mask=active, other=0
        ).to(tl.int64)
        K = tl.load(
            key_cache_ptr
            + page[:, None, None] * stride_k_cache_0
            + k_off_page[None, :, :],
            mask=active[:, None, None],
            other=0.0,
            cache_modifier=".cg",
        ).to(Q.dtype)
        V = tl.load(
            value_cache_ptr
            + page[:, None, None] * stride_v_cache_0
            + v_off_page[None, :, :],
            mask=active[:, None, None],
            other=0.0,
            cache_modifier=".cg",
        ).to(Q.dtype)
        S = qk_scale * tl.dot(Q, K)
        S = tl.where(
            j[:, None, None] * TILE + offs_t[None, None, :] < seq_len, S, float("-inf")
        )
        m_j = tl.maximum(M, tl.max(S, axis=2))
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
        P = tl.math.exp2(S - m_j[:, :, None])
        l_j = tl.sum(P, axis=2)
        alpha = tl.math.exp2(M - m_j)
        acc = acc * alpha[:, :, None]
        L = L * alpha + l_j
        M = m_j
        acc = tl.dot(P.to(V.dtype), V, acc=acc)
    acc = acc * out_factor
    acc4 = tl.reshape(acc, (2, 16, 2, HD))
    sel = tl.arange(0, 2)[None, None, :, None] == (offs_m // 8)[None, :, None, None]
    out = tl.sum(tl.where(sel, acc4, 0.0), axis=2)
    segment_live = (segm_tile_start * TILE < seq_len)[:, None]
    M = tl.where(segment_live, M, float("-inf"))
    L = tl.where(segment_live, L, 0.0)
    out = tl.where(segment_live[:, :, None], out, 0.0)
    overall_max = tl.max(M, axis=0)
    rescale = tl.math.exp2(M - overall_max[None, :])
    overall_expsum = tl.sum(L * rescale, axis=0)
    numerator = tl.sum(out * rescale[:, :, None], axis=0)
    result = tl.where(
        overall_expsum[:, None] == 0.0, 0.0, numerator / overall_expsum[:, None]
    )
    if out_scale_ptr is not None:
        result = result * (1.0 / tl.load(out_scale_ptr))
    if output_ptr.dtype.element_ty == tl.float8e4nv:
        result = tl.clamp(result, -448.0, 448.0)
    offs_d = tl.arange(0, HD)
    output_offset = (
        seq_idx.to(tl.int64) * output_stride_0
        + q_head[:, None] * output_stride_1
        + offs_d[None, :]
    )
    tl.store(output_ptr + output_offset, result)
