# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 FP8 GEMM with a per-token A scale and a per-channel B scale (ptpc).

Y[m, n] = (sum_k A[m, k] * B[n, k]) * a_scale[m] * b_scale[n] (+ bias[n]), FP32 accumulation, A [M, K] and
B [N, K] e4m3 with unit K stride. The pipeline is the gemm_a16w16 bandwidth_bound one: TDM loads into an
NUM_BUFFERS-deep LDS ring, the last K tile peeled with set_bounds so the TDM engine zero-fills past K in both
operands (any K with 16-byte row strides works, e.g. K = 2880).
"""

import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_gemm_a8w8_bandwidth_bound_repr = make_kernel_repr(
    "_gemm_a8w8_gfx1250_bandwidth_bound_kernel",
    ["BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS", "ADD_BIAS"],
)

# Instruction K of the gfx1250 FP8 WMMA (v_wmma_f32_16x16x128_fp8_fp8); BLOCK_K must be a multiple.
WMMA_K_FP8 = 128


@gluon.jit
def _load_operands(a_buffer, b_buffer, idx, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B):
    cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
        a_buffer.index(idx), OPERAND_LAYOUT_A
    )
    cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
        b_buffer.index(idx).permute([1, 0]), OPERAND_LAYOUT_B
    )
    return cur_a, cur_b


@gluon.jit(repr=_gemm_a8w8_bandwidth_bound_repr)
def _gemm_a8w8_gfx1250_bandwidth_bound_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_cm,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    ADD_BIAS: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_ptr + pid_m * BLOCK_M * stride_am,
        shape=(M - pid_m * BLOCK_M, K),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_LAYOUT_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_ptr + pid_n * BLOCK_N * stride_bn,
        shape=(N - pid_n * BLOCK_N, K),
        strides=(stride_bn, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_LAYOUT_B,
    )
    a_buffer = gl.allocate_shared_memory(
        a_ptr.type.element_ty,
        shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
        layout=SHARED_LAYOUT_A,
    )
    b_buffer = gl.allocate_shared_memory(
        b_ptr.type.element_ty,
        shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K],
        layout=SHARED_LAYOUT_B,
    )

    load_idx = 0
    compute_idx = 0
    accumulator = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    for _ in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )
        load_idx += 1

    num_k_tiles = gl.cdiv(K, BLOCK_K)
    for _ in range(num_k_tiles - (NUM_BUFFERS - 1) - 1):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )
        load_idx += 1
        cur_a, cur_b = _load_operands(
            a_buffer,
            b_buffer,
            compute_idx % NUM_BUFFERS,
            OPERAND_LAYOUT_A,
            OPERAND_LAYOUT_B,
        )
        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
        compute_idx += 1

    # Peeled last K tile: install the true remaining K extent so a partial tile is zero-filled in A and B.
    k_main = (num_k_tiles - 1) * BLOCK_K
    a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
        a_desc, set_bounds=[M - pid_m * BLOCK_M, K - k_main]
    )
    b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
        b_desc, set_bounds=[N - pid_n * BLOCK_N, K - k_main]
    )
    gl.amd.gfx1250.tdm.async_load(
        a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
    )
    gl.amd.gfx1250.tdm.async_load(
        b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
    )
    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
    load_idx += 1
    cur_a, cur_b = _load_operands(
        a_buffer,
        b_buffer,
        compute_idx % NUM_BUFFERS,
        OPERAND_LAYOUT_A,
        OPERAND_LAYOUT_B,
    )
    accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
    compute_idx += 1

    for i in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * 2)
        cur_a, cur_b = _load_operands(
            a_buffer,
            b_buffer,
            compute_idx % NUM_BUFFERS,
            OPERAND_LAYOUT_A,
            OPERAND_LAYOUT_B,
        )
        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
        compute_idx += 1

    offs_cm = pid_m * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT)
    )
    offs_cn = pid_n * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, WMMA_LAYOUT)
    )
    a_scale = gl.load(a_scale_ptr + offs_cm, mask=offs_cm < M, other=0.0)
    b_scale = gl.load(b_scale_ptr + offs_cn, mask=offs_cn < N, other=0.0)
    accumulator = accumulator * a_scale[:, None] * b_scale[None, :]
    if ADD_BIAS:
        bias = gl.load(bias_ptr + offs_cn, mask=offs_cn < N, other=0.0)
        accumulator = accumulator + bias.to(gl.float32)[None, :]

    # buffer_store offsets are 32-bit: rebase C to this block in int64.
    c_base = (
        c_ptr
        + (pid_m * BLOCK_M).to(gl.int64) * stride_cm
        + (pid_n * BLOCK_N).to(gl.int64)
    )
    offs_c = stride_cm * (offs_cm[:, None] - pid_m * BLOCK_M) + (
        offs_cn[None, :] - pid_n * BLOCK_N
    )
    mask_c = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    gl.amd.gfx1250.buffer_store(
        accumulator.to(c_ptr.type.element_ty), c_base, offs_c, mask=mask_c
    )


_gemm_a8w8_splitk_repr = make_kernel_repr(
    "_gemm_a8w8_gfx1250_splitk_kernel",
    ["BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS", "SPLIT_K", "ADD_BIAS"],
)


@gluon.jit(repr=_gemm_a8w8_splitk_repr)
def _gemm_a8w8_gfx1250_splitk_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    ws_ptr,
    cnt_ptr,
    a_scale_ptr,
    b_scale_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_cm,
    K_SPLIT,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SPLIT_K: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    ADD_BIAS: gl.constexpr,
):
    """Split-K variant of the bandwidth-bound kernel, single launch (small-M decode: more WGs, shorter K chains).

    Grid (tiles, SPLIT_K). Split s covers K range [s * K_SPLIT, min(K, (s + 1) * K_SPLIT)), K_SPLIT a multiple of
    BLOCK_K; every split runs the same cdiv(K_SPLIT, BLOCK_K) K tiles and the TDM descriptor bound (= the split's
    true K extent) zero-fills whatever lies past it. Each split stores its FP32 partial to ws[s] (L2-resident),
    then bumps the tile's counter (acq_rel, agent scope) after a CTA barrier; the split that arrives last sums the
    other partials into its registers, applies scales / bias, stores C and resets the counter to 0, so the
    counters are self-cleaning across calls and CUDA-graph replays (they must start at 0 once).
    The host keeps NUM_BUFFERS <= cdiv(K_SPLIT, BLOCK_K).
    """
    pid = gl.program_id(axis=0)
    pid_k = gl.program_id(axis=1)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    k_start = pid_k * K_SPLIT
    k_len = gl.minimum(K - k_start, K_SPLIT)

    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_ptr + pid_m * BLOCK_M * stride_am + k_start,
        shape=(M - pid_m * BLOCK_M, k_len),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_LAYOUT_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_ptr + pid_n * BLOCK_N * stride_bn + k_start,
        shape=(N - pid_n * BLOCK_N, k_len),
        strides=(stride_bn, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_LAYOUT_B,
    )
    a_buffer = gl.allocate_shared_memory(
        a_ptr.type.element_ty,
        shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
        layout=SHARED_LAYOUT_A,
    )
    b_buffer = gl.allocate_shared_memory(
        b_ptr.type.element_ty,
        shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K],
        layout=SHARED_LAYOUT_B,
    )

    load_idx = 0
    compute_idx = 0
    accumulator = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    for _ in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, load_idx * BLOCK_K], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, load_idx * BLOCK_K], b_buffer.index(load_idx % NUM_BUFFERS)
        )
        load_idx += 1

    num_k_tiles = gl.cdiv(K_SPLIT, BLOCK_K)
    for _ in range(num_k_tiles - (NUM_BUFFERS - 1)):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, load_idx * BLOCK_K], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, load_idx * BLOCK_K], b_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
        load_idx += 1
        cur_a, cur_b = _load_operands(
            a_buffer,
            b_buffer,
            compute_idx % NUM_BUFFERS,
            OPERAND_LAYOUT_A,
            OPERAND_LAYOUT_B,
        )
        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
        compute_idx += 1

    for i in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * 2)
        cur_a, cur_b = _load_operands(
            a_buffer,
            b_buffer,
            compute_idx % NUM_BUFFERS,
            OPERAND_LAYOUT_A,
            OPERAND_LAYOUT_B,
        )
        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
        compute_idx += 1

    offs_cm = pid_m * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT)
    )
    offs_cn = pid_n * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, WMMA_LAYOUT)
    )
    mask_c = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    # Partial of this split: ws[pid_k, m, n] (fp32, row stride N). Offsets inside one split stay < 2^31.
    offs_w = (offs_cm[:, None] - pid_m * BLOCK_M) * N + (offs_cn[None, :] - pid_n * BLOCK_N)
    tile_base = (pid_m * BLOCK_M).to(gl.int64) * N + pid_n * BLOCK_N
    split_elems = M.to(gl.int64) * N
    gl.amd.gfx1250.buffer_store(
        accumulator, ws_ptr + pid_k * split_elems + tile_base, offs_w, mask=mask_c
    )
    # Every wave's partial stores complete before the counter release (the barrier waits on them).
    gl.barrier()
    tile_id = pid
    arrived = gl.atomic_add(cnt_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
    gl.barrier()
    if arrived == SPLIT_K - 1:
        for s in gl.static_range(SPLIT_K):
            if s != pid_k:
                part = gl.amd.gfx1250.buffer_load(
                    ws_ptr + s * split_elems + tile_base, offs_w, mask=mask_c, other=0.0
                )
                accumulator = accumulator + part
        a_scale = gl.load(a_scale_ptr + offs_cm, mask=offs_cm < M, other=0.0)
        b_scale = gl.load(b_scale_ptr + offs_cn, mask=offs_cn < N, other=0.0)
        accumulator = accumulator * a_scale[:, None] * b_scale[None, :]
        if ADD_BIAS:
            bias = gl.load(bias_ptr + offs_cn, mask=offs_cn < N, other=0.0)
            accumulator = accumulator + bias.to(gl.float32)[None, :]
        c_base = (
            c_ptr
            + (pid_m * BLOCK_M).to(gl.int64) * stride_cm
            + (pid_n * BLOCK_N).to(gl.int64)
        )
        offs_c = stride_cm * (offs_cm[:, None] - pid_m * BLOCK_M) + (
            offs_cn[None, :] - pid_n * BLOCK_N
        )
        gl.amd.gfx1250.buffer_store(
            accumulator.to(c_ptr.type.element_ty), c_base, offs_c, mask=mask_c
        )
        gl.atomic_xchg(cnt_ptr + tile_id, 0, sem="relaxed", scope="gpu")
