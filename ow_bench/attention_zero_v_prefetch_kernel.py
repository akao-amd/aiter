# SPDX-License-Identifier: MIT
# BRIEF v1 + Amendment1: unsubmitted private segment-0 hybrid unit draft.
"""Private one-warp unconditional-PV V transport; no production dispatch."""
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.attention.unified_attention import cdiv_fn
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_zero_v_prefetch_repr = make_kernel_repr(
    "_bench_attention_zero_v_always_pv",
    ["num_query_heads", "NUM_SEGMENTS_PER_SEQ", "IS_Q_FP8", "USE_SINKS"],
)


@triton.jit(repr=_zero_v_prefetch_repr)
def _kernel_attention_zero_v_prefetch(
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
    v_finite_bits_ptr,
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
    v_ownership_enable_ptr=None,
):
    """GQA-8, head size 64, page 64, all-decode split-KV producer for two adjacent KV heads.

    BLOCK_M is 16 = 8 query heads x 2 KV heads, so no row is padding. QK runs against both
    heads' K at once through a block-diagonal Q (zeros outside each row's own head half);
    PV accumulates [16, 128] and each row keeps its own head's half. Writes the same split
    partials as kernel_unified_attention with GRID_3D (split KV only), so the same reduce follows.
    """
    HD: tl.constexpr = 64
    TILE: tl.constexpr = 64
    tl.static_assert(NUM_SEGMENTS_PER_SEQ > 1)
    pair_idx = tl.program_id(0)
    seq_idx = tl.program_id(1)
    segm_idx = tl.program_id(2)
    RCP_LN2 = 1.4426950408889634
    qk_scale = scale * RCP_LN2
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE)
    segm_tile_start = segm_idx * tiles_per_segment
    if segm_tile_start * TILE >= seq_len:
        return
    ownership_ok = True
    if v_ownership_enable_ptr is not None:
        ownership_ok = (
            tl.load(v_ownership_enable_ptr, cache_modifier=".cg", volatile=True) == 1
        )
    num_tiles = cdiv_fn(seq_len, TILE)
    tile_end = tl.minimum(segm_tile_start + tiles_per_segment, num_tiles)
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
    if USE_SINKS:
        if segm_idx == 0:
            M = tl.load(sink_ptr + q_head).to(tl.float32) * RCP_LN2
        else:
            M = tl.full([16], float("-inf"), dtype=tl.float32)
    else:
        M = tl.full([16], float("-inf"), dtype=tl.float32)
    L = tl.full([16], 1.0, dtype=tl.float32)
    acc = tl.zeros([16, 2 * HD], dtype=tl.float32)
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
    if segm_idx == 0:
        prefetch_v = False
        for j in tl.range(segm_tile_start, tile_end, num_stages=2):
            page = tl.load(block_tables_ptr + block_table_offset + j).to(tl.int64)
            K = tl.load(
                key_cache_ptr + page * stride_k_cache_0 + k_off_page,
                cache_modifier=".cg",
            ).to(Q.dtype)
            V = tl.zeros([TILE, 2 * HD], Q.dtype)
            if prefetch_v:
                V = tl.load(
                    value_cache_ptr + page * stride_v_cache_0 + v_off_page,
                    cache_modifier=".cg",
                ).to(Q.dtype)
            S = qk_scale * tl.dot(Q, K)
            if (j + 1) * TILE > seq_len:
                S = tl.where((j * TILE + offs_t)[None, :] < seq_len, S, float("-inf"))
            m_j = tl.maximum(M, tl.max(S, axis=1))
            m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
            P = tl.math.exp2(S - m_j[:, None])
            l_j = tl.sum(P, axis=1)
            alpha = tl.math.exp2(M - m_j)
            acc = acc * alpha[:, None]
            L = L * alpha + l_j
            M = m_j
            P8 = P.to(Q.dtype)
            raw_nonzero = tl.reduce_or(
                tl.reduce_or(P8.to(tl.uint8, bitcast=True).to(tl.int32), axis=1), axis=0
            )
            need_v = True
            if (j + 1) * TILE <= seq_len and raw_nonzero == 0:
                finite_words = tl.load(
                    v_finite_bits_ptr
                    + page * (num_query_heads // 8)
                    + kv_head0
                    + tl.arange(0, 2)
                )
                need_v = (not ownership_ok) | (
                    tl.sum((finite_words != -1).to(tl.int32), axis=0) != 0
                )
            if need_v and (not prefetch_v):
                V = tl.load(
                    value_cache_ptr + page * stride_v_cache_0 + v_off_page,
                    cache_modifier=".cg",
                ).to(Q.dtype)
            acc = tl.dot(P8, V, acc=acc)
            prefetch_v = need_v
    else:
        for j in range(segm_tile_start, tile_end):
            page = tl.load(block_tables_ptr + block_table_offset + j).to(tl.int64)
            K = tl.load(
                key_cache_ptr + page * stride_k_cache_0 + k_off_page,
                cache_modifier=".cg",
            ).to(Q.dtype)
            V = tl.load(
                value_cache_ptr + page * stride_v_cache_0 + v_off_page,
                cache_modifier=".cg",
            ).to(Q.dtype)
            S = qk_scale * tl.dot(Q, K)
            if (j + 1) * TILE > seq_len:
                S = tl.where((j * TILE + offs_t)[None, :] < seq_len, S, float("-inf"))
            m_j = tl.maximum(M, tl.max(S, axis=1))
            m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
            P = tl.math.exp2(S - m_j[:, None])
            l_j = tl.sum(P, axis=1)
            alpha = tl.math.exp2(M - m_j)
            acc = acc * alpha[:, None]
            L = L * alpha + l_j
            M = m_j
            acc = tl.dot(P.to(V.dtype), V, acc=acc)
    acc = acc * out_factor
    acc3 = tl.reshape(acc, (16, 2, HD))
    sel = tl.arange(0, 2)[None, :, None] == (offs_m // 8)[:, None, None]
    out = tl.sum(tl.where(sel, acc3, 0.0), axis=1)
    offs_d = tl.arange(0, HD)
    segm_output_offset = (
        seq_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HD)
        + q_head[:, None] * (NUM_SEGMENTS_PER_SEQ * HD)
        + segm_idx * HD
        + offs_d[None, :]
    )
    tl.store(segm_output_ptr + segm_output_offset, out)
    segm_offset = (
        seq_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + q_head * NUM_SEGMENTS_PER_SEQ
        + segm_idx
    )
    tl.store(segm_max_ptr + segm_offset, M)
    tl.store(segm_expsum_ptr + segm_offset, L)
