# SPDX-License-Identifier: MIT
# BRIEF v1 + Amendment1
"""Private one-warp unconditional-PV V transport; no production dispatch."""

import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.attention.unified_attention import cdiv_fn
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_zero_v_prefetch_repr = make_kernel_repr(
    "_bench_attention_zero_v_pair_counter",
    ["num_query_heads", "NUM_SEGMENTS_PER_SEQ", "IS_Q_FP8", "USE_SINKS"],
)


@triton.jit(repr=_zero_v_prefetch_repr)
def _kernel_attention_zero_v_pair_counter(
    segm_output_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_PER_SEQ, 64] fp32
    segm_max_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_PER_SEQ] fp32
    segm_expsum_ptr,  # [num_seqs, num_query_heads, NUM_SEGMENTS_PER_SEQ] fp32
    query_ptr,  # [num_seqs, num_query_heads, 64], one decode token per seq
    key_cache_ptr,  # [num_blks, 64, num_kv_heads, 64] fp8, contiguous
    value_cache_ptr,  # [num_blks, 64, num_kv_heads, 64] fp8, contiguous
    sink_ptr,  # [num_query_heads] or None
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    scale,  # float32
    q_descale_ptr,
    k_descale_ptr,
    v_descale_ptr,
    v_finite_bits_ptr,
    page_stats_ptr,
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
    # split KV only: the reduce normalises (the wrapper routes NUM_SEGMENTS > 1 here)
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

    offs_m = tl.arange(
        0, 16
    )  # row m: query head 16 * pair_idx + m, KV head 2 * pair_idx + m // 8
    offs_d2 = tl.arange(
        0, 2 * HD
    )  # both heads' dims, head-major: column c = (c // 64, c % 64)
    offs_t = tl.arange(0, TILE)
    q_head = pair_idx * 16 + offs_m

    # block-diagonal Q [16, 128]: row m holds its query in its own KV head's 64 columns
    own = (offs_d2[None, :] // HD) == (offs_m[:, None] // 8)
    q_off = (
        seq_idx * query_stride_0
        + q_head[:, None] * query_stride_1
        + (offs_d2[None, :] % HD)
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

    # in-page offsets of the two heads (adjacent in NHD: 128 contiguous bytes a token)
    kv_head0 = pair_idx * 2
    k_off_page = (
        kv_head0 * HD + offs_d2[:, None] + offs_t[None, :] * stride_k_cache_1
    )  # [128, 64]
    v_off_page = (
        kv_head0 * HD + offs_t[:, None] * stride_v_cache_1 + offs_d2[None, :]
    )  # [64, 128]
    block_table_offset = seq_idx * block_table_stride

    stat_pages = 0
    stat_zero = 0
    stat_zz = 0
    stat_zn = 0
    stat_nz = 0
    stat_nn = 0
    stat_first = 0
    stat_last = 0
    stat_omitted = 0
    stat_unknown = 0
    stat_prev_zero = False
    prefetch_v = segm_idx != 0
    for j in tl.range(segm_tile_start, tile_end, num_stages=2):
        page = tl.load(block_tables_ptr + block_table_offset + j).to(tl.int64)
        K = tl.load(
            key_cache_ptr + page * stride_k_cache_0 + k_off_page, cache_modifier=".cg"
        ).to(Q.dtype)
        V = tl.zeros([TILE, 2 * HD], Q.dtype)
        if prefetch_v:
            V = tl.load(
                value_cache_ptr + page * stride_v_cache_0 + v_off_page,
                cache_modifier=".cg",
            ).to(Q.dtype)
        S = qk_scale * tl.dot(Q, K)  # [16, 64]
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
        if need_v and not prefetch_v:
            V = tl.load(
                value_cache_ptr + page * stride_v_cache_0 + v_off_page,
                cache_modifier=".cg",
            ).to(Q.dtype)
        # Diagnostic-only counters; this clone is never timed.
        if (j + 1) * TILE <= seq_len:
            stat_is_zero = raw_nonzero == 0
            stat_pages += 1
            stat_zero += stat_is_zero.to(tl.int32)
            if j == segm_tile_start:
                stat_first = stat_is_zero.to(tl.int32)
            else:
                stat_zz += (stat_prev_zero & stat_is_zero).to(tl.int32)
                stat_zn += (stat_prev_zero & (not stat_is_zero)).to(tl.int32)
                stat_nz += ((not stat_prev_zero) & stat_is_zero).to(tl.int32)
                stat_nn += ((not stat_prev_zero) & (not stat_is_zero)).to(tl.int32)
            stat_last = stat_is_zero.to(tl.int32)
            stat_prev_zero = stat_is_zero
            stat_omitted += ((not prefetch_v) & (not need_v)).to(tl.int32)
            stat_unknown += (stat_is_zero & need_v).to(tl.int32)
        acc = tl.dot(P8, V, acc=acc)
        prefetch_v = need_v

    acc = acc * out_factor
    # keep each row's own head half: [16, 2, 64] -> [16, 64]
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

    stat_index = tl.arange(0, 16)
    stat_result = tl.full([16], 0, tl.int32)
    stat_result += tl.where(stat_index == 0, stat_pages, 0)
    stat_result += tl.where(stat_index == 1, stat_zero, 0)
    stat_result += tl.where(stat_index == 2, stat_zz, 0)
    stat_result += tl.where(stat_index == 3, stat_zn, 0)
    stat_result += tl.where(stat_index == 4, stat_nz, 0)
    stat_result += tl.where(stat_index == 5, stat_nn, 0)
    stat_result += tl.where(stat_index == 6, stat_first, 0)
    stat_result += tl.where(stat_index == 7, stat_last, 0)
    stat_result += tl.where(stat_index == 8, stat_first + stat_nz, 0)
    stat_result += tl.where(
        stat_index == 9, stat_zz + tl.where(segm_idx == 0, stat_first, 0), 0
    )
    stat_result += tl.where(stat_index == 10, stat_omitted, 0)
    stat_result += tl.where(stat_index == 11, stat_unknown, 0)
    stat_base = ((seq_idx * 2 + pair_idx) * NUM_SEGMENTS_PER_SEQ + segm_idx) * 12
    tl.store(page_stats_ptr + stat_base + stat_index, stat_result, mask=stat_index < 12)
