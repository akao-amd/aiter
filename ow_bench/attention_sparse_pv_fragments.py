"""BRIEF v1 + Amendment1: fixed-size sparse-PV unit fragments only.

No serving imports. Plain V token rows, all64 tokens valid. Explicit raw
matrix-result waits. Native packing, accumulation and replay need tests.
"""

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl


@g.jit
def dense_pv(P, Value, C, Output, STRIDE_BYTES: gl.constexpr):
    score_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
    rows = gl.arange(0, 16, layout=gl.SliceLayout(1, score_layout))
    tokens = gl.arange(0, 64, layout=gl.SliceLayout(0, score_layout))
    P8 = gl.load(P + rows[:, None] * 64 + tokens[None, :])
    pv_layout: gl.constexpr = gl.amd.AMDWMMALayout(3, False, [], [], [16, 16, 64])
    orows = gl.arange(0, 16, layout=gl.SliceLayout(1, pv_layout))
    odims = gl.arange(0, 128, layout=gl.SliceLayout(0, pv_layout))
    acc = gl.load(C + orows[:, None] * 64 + odims[None, :] % 64)
    blocked: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
    vt = gl.arange(0, 64, layout=gl.SliceLayout(1, blocked))
    vd = gl.arange(0, 128, layout=gl.SliceLayout(0, blocked))
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vd[None, :], cache_modifier=".cg"
    )
    P8 = gl.convert_layout(P8, gl.DotOperandLayout(0, pv_layout, k_width=16))
    value = gl.convert_layout(value, gl.DotOperandLayout(1, pv_layout, k_width=16))
    acc = gl.amd.gfx1250.wmma(P8, value, acc)
    acc = gl.convert_layout(acc, score_layout)
    dims = gl.arange(0, 128, layout=gl.SliceLayout(0, score_layout))
    chosen = dims[None, :] // 64 == rows[:, None] // 8
    gl.store(Output + rows[:, None] * 64 + dims[None, :] % 64, acc, mask=chosen)


@g.jit
def scalar_sparse_pv(P, Value, C, Output, STRIDE_BYTES: gl.constexpr):
    score_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
    rows = gl.arange(0, 16, layout=gl.SliceLayout(1, score_layout))
    tokens = gl.arange(0, 64, layout=gl.SliceLayout(0, score_layout))
    P8 = gl.load(P + rows[:, None] * 64 + tokens[None, :])
    lane_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    lane = gl.arange(0, 32, layout=lane_layout)
    acc_0_0 = gl.load(C + (lane // 16 * 8 + 0) * 64 + lane % 16 + 0)
    acc_0_1 = gl.load(C + (lane // 16 * 8 + 1) * 64 + lane % 16 + 0)
    acc_0_2 = gl.load(C + (lane // 16 * 8 + 2) * 64 + lane % 16 + 0)
    acc_0_3 = gl.load(C + (lane // 16 * 8 + 3) * 64 + lane % 16 + 0)
    acc_0_4 = gl.load(C + (lane // 16 * 8 + 4) * 64 + lane % 16 + 0)
    acc_0_5 = gl.load(C + (lane // 16 * 8 + 5) * 64 + lane % 16 + 0)
    acc_0_6 = gl.load(C + (lane // 16 * 8 + 6) * 64 + lane % 16 + 0)
    acc_0_7 = gl.load(C + (lane // 16 * 8 + 7) * 64 + lane % 16 + 0)
    acc_1_0 = gl.load(C + (lane // 16 * 8 + 0) * 64 + lane % 16 + 16)
    acc_1_1 = gl.load(C + (lane // 16 * 8 + 1) * 64 + lane % 16 + 16)
    acc_1_2 = gl.load(C + (lane // 16 * 8 + 2) * 64 + lane % 16 + 16)
    acc_1_3 = gl.load(C + (lane // 16 * 8 + 3) * 64 + lane % 16 + 16)
    acc_1_4 = gl.load(C + (lane // 16 * 8 + 4) * 64 + lane % 16 + 16)
    acc_1_5 = gl.load(C + (lane // 16 * 8 + 5) * 64 + lane % 16 + 16)
    acc_1_6 = gl.load(C + (lane // 16 * 8 + 6) * 64 + lane % 16 + 16)
    acc_1_7 = gl.load(C + (lane // 16 * 8 + 7) * 64 + lane % 16 + 16)
    acc_2_0 = gl.load(C + (lane // 16 * 8 + 0) * 64 + lane % 16 + 32)
    acc_2_1 = gl.load(C + (lane // 16 * 8 + 1) * 64 + lane % 16 + 32)
    acc_2_2 = gl.load(C + (lane // 16 * 8 + 2) * 64 + lane % 16 + 32)
    acc_2_3 = gl.load(C + (lane // 16 * 8 + 3) * 64 + lane % 16 + 32)
    acc_2_4 = gl.load(C + (lane // 16 * 8 + 4) * 64 + lane % 16 + 32)
    acc_2_5 = gl.load(C + (lane // 16 * 8 + 5) * 64 + lane % 16 + 32)
    acc_2_6 = gl.load(C + (lane // 16 * 8 + 6) * 64 + lane % 16 + 32)
    acc_2_7 = gl.load(C + (lane // 16 * 8 + 7) * 64 + lane % 16 + 32)
    acc_3_0 = gl.load(C + (lane // 16 * 8 + 0) * 64 + lane % 16 + 48)
    acc_3_1 = gl.load(C + (lane // 16 * 8 + 1) * 64 + lane % 16 + 48)
    acc_3_2 = gl.load(C + (lane // 16 * 8 + 2) * 64 + lane % 16 + 48)
    acc_3_3 = gl.load(C + (lane // 16 * 8 + 3) * 64 + lane % 16 + 48)
    acc_3_4 = gl.load(C + (lane // 16 * 8 + 4) * 64 + lane % 16 + 48)
    acc_3_5 = gl.load(C + (lane // 16 * 8 + 5) * 64 + lane % 16 + 48)
    acc_3_6 = gl.load(C + (lane // 16 * 8 + 6) * 64 + lane % 16 + 48)
    acc_3_7 = gl.load(C + (lane // 16 * 8 + 7) * 64 + lane % 16 + 48)
    pack_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 1], [0, 1])
    lane = gl.arange(0, 32, layout=lane_layout)
    metadata = gl.where(lane % 16 < 8, 0x44444444, 0xEEEEEEEE).to(gl.int32)
    a = gl.permute(P8.reshape(16, 4, 2, 8), (1, 3, 2, 0)).reshape(32, 32)
    a = gl.convert_layout(a, pack_layout).to(gl.uint8, bitcast=True)
    a_bits = gl.permute(a.reshape(2, 2, 2, 2, 2, 32), (5, 0, 1, 2, 3, 4))
    a_b0_0, a_b0_1 = gl.split(a_bits)
    a_b1_0, a_b1_2 = gl.split(a_b0_0)
    a_b1_1, a_b1_3 = gl.split(a_b0_1)
    a_b2_0, a_b2_4 = gl.split(a_b1_0)
    a_b2_2, a_b2_6 = gl.split(a_b1_2)
    a_b2_1, a_b2_5 = gl.split(a_b1_1)
    a_b2_3, a_b2_7 = gl.split(a_b1_3)
    a_b3_0, a_b3_8 = gl.split(a_b2_0)
    a_b3_4, a_b3_12 = gl.split(a_b2_4)
    a_b3_2, a_b3_10 = gl.split(a_b2_2)
    a_b3_6, a_b3_14 = gl.split(a_b2_6)
    a_b3_1, a_b3_9 = gl.split(a_b2_1)
    a_b3_5, a_b3_13 = gl.split(a_b2_5)
    a_b3_3, a_b3_11 = gl.split(a_b2_3)
    a_b3_7, a_b3_15 = gl.split(a_b2_7)
    a_b4_0, a_b4_16 = gl.split(a_b3_0)
    a_b4_8, a_b4_24 = gl.split(a_b3_8)
    a_b4_4, a_b4_20 = gl.split(a_b3_4)
    a_b4_12, a_b4_28 = gl.split(a_b3_12)
    a_b4_2, a_b4_18 = gl.split(a_b3_2)
    a_b4_10, a_b4_26 = gl.split(a_b3_10)
    a_b4_6, a_b4_22 = gl.split(a_b3_6)
    a_b4_14, a_b4_30 = gl.split(a_b3_14)
    a_b4_1, a_b4_17 = gl.split(a_b3_1)
    a_b4_9, a_b4_25 = gl.split(a_b3_9)
    a_b4_5, a_b4_21 = gl.split(a_b3_5)
    a_b4_13, a_b4_29 = gl.split(a_b3_13)
    a_b4_3, a_b4_19 = gl.split(a_b3_3)
    a_b4_11, a_b4_27 = gl.split(a_b3_11)
    a_b4_7, a_b4_23 = gl.split(a_b3_7)
    a_b4_15, a_b4_31 = gl.split(a_b3_15)
    a0 = gl.convert_layout(
        (
            a_b4_0.to(gl.uint32)
            | (a_b4_1.to(gl.uint32) << 8)
            | (a_b4_2.to(gl.uint32) << 16)
            | (a_b4_3.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    a1 = gl.convert_layout(
        (
            a_b4_4.to(gl.uint32)
            | (a_b4_5.to(gl.uint32) << 8)
            | (a_b4_6.to(gl.uint32) << 16)
            | (a_b4_7.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    a2 = gl.convert_layout(
        (
            a_b4_8.to(gl.uint32)
            | (a_b4_9.to(gl.uint32) << 8)
            | (a_b4_10.to(gl.uint32) << 16)
            | (a_b4_11.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    a3 = gl.convert_layout(
        (
            a_b4_12.to(gl.uint32)
            | (a_b4_13.to(gl.uint32) << 8)
            | (a_b4_14.to(gl.uint32) << 16)
            | (a_b4_15.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    a4 = gl.convert_layout(
        (
            a_b4_16.to(gl.uint32)
            | (a_b4_17.to(gl.uint32) << 8)
            | (a_b4_18.to(gl.uint32) << 16)
            | (a_b4_19.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    a5 = gl.convert_layout(
        (
            a_b4_20.to(gl.uint32)
            | (a_b4_21.to(gl.uint32) << 8)
            | (a_b4_22.to(gl.uint32) << 16)
            | (a_b4_23.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    a6 = gl.convert_layout(
        (
            a_b4_24.to(gl.uint32)
            | (a_b4_25.to(gl.uint32) << 8)
            | (a_b4_26.to(gl.uint32) << 16)
            | (a_b4_27.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    a7 = gl.convert_layout(
        (
            a_b4_28.to(gl.uint32)
            | (a_b4_29.to(gl.uint32) << 8)
            | (a_b4_30.to(gl.uint32) << 16)
            | (a_b4_31.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    blocked: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [1, 1], [1, 0])
    vc = gl.arange(0, 128, layout=gl.SliceLayout(1, blocked))
    vd = gl.arange(0, 16, layout=gl.SliceLayout(0, blocked))
    vt = 2 * (vc // 4) + vc % 2
    vh = (vc // 2) % 2
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vh[:, None] * 64 + vd[None, :] + 0,
        cache_modifier=".cg",
    )
    b = gl.permute(value.reshape(4, 2, 16, 16), (0, 2, 1, 3)).reshape(64, 32)
    b = gl.convert_layout(b, pack_layout).to(gl.uint8, bitcast=True)
    b_bits = gl.permute(b.reshape(2, 2, 2, 2, 2, 2, 32), (6, 0, 1, 2, 3, 4, 5))
    b_b0_0, b_b0_1 = gl.split(b_bits)
    b_b1_0, b_b1_2 = gl.split(b_b0_0)
    b_b1_1, b_b1_3 = gl.split(b_b0_1)
    b_b2_0, b_b2_4 = gl.split(b_b1_0)
    b_b2_2, b_b2_6 = gl.split(b_b1_2)
    b_b2_1, b_b2_5 = gl.split(b_b1_1)
    b_b2_3, b_b2_7 = gl.split(b_b1_3)
    b_b3_0, b_b3_8 = gl.split(b_b2_0)
    b_b3_4, b_b3_12 = gl.split(b_b2_4)
    b_b3_2, b_b3_10 = gl.split(b_b2_2)
    b_b3_6, b_b3_14 = gl.split(b_b2_6)
    b_b3_1, b_b3_9 = gl.split(b_b2_1)
    b_b3_5, b_b3_13 = gl.split(b_b2_5)
    b_b3_3, b_b3_11 = gl.split(b_b2_3)
    b_b3_7, b_b3_15 = gl.split(b_b2_7)
    b_b4_0, b_b4_16 = gl.split(b_b3_0)
    b_b4_8, b_b4_24 = gl.split(b_b3_8)
    b_b4_4, b_b4_20 = gl.split(b_b3_4)
    b_b4_12, b_b4_28 = gl.split(b_b3_12)
    b_b4_2, b_b4_18 = gl.split(b_b3_2)
    b_b4_10, b_b4_26 = gl.split(b_b3_10)
    b_b4_6, b_b4_22 = gl.split(b_b3_6)
    b_b4_14, b_b4_30 = gl.split(b_b3_14)
    b_b4_1, b_b4_17 = gl.split(b_b3_1)
    b_b4_9, b_b4_25 = gl.split(b_b3_9)
    b_b4_5, b_b4_21 = gl.split(b_b3_5)
    b_b4_13, b_b4_29 = gl.split(b_b3_13)
    b_b4_3, b_b4_19 = gl.split(b_b3_3)
    b_b4_11, b_b4_27 = gl.split(b_b3_11)
    b_b4_7, b_b4_23 = gl.split(b_b3_7)
    b_b4_15, b_b4_31 = gl.split(b_b3_15)
    b_b5_0, b_b5_32 = gl.split(b_b4_0)
    b_b5_16, b_b5_48 = gl.split(b_b4_16)
    b_b5_8, b_b5_40 = gl.split(b_b4_8)
    b_b5_24, b_b5_56 = gl.split(b_b4_24)
    b_b5_4, b_b5_36 = gl.split(b_b4_4)
    b_b5_20, b_b5_52 = gl.split(b_b4_20)
    b_b5_12, b_b5_44 = gl.split(b_b4_12)
    b_b5_28, b_b5_60 = gl.split(b_b4_28)
    b_b5_2, b_b5_34 = gl.split(b_b4_2)
    b_b5_18, b_b5_50 = gl.split(b_b4_18)
    b_b5_10, b_b5_42 = gl.split(b_b4_10)
    b_b5_26, b_b5_58 = gl.split(b_b4_26)
    b_b5_6, b_b5_38 = gl.split(b_b4_6)
    b_b5_22, b_b5_54 = gl.split(b_b4_22)
    b_b5_14, b_b5_46 = gl.split(b_b4_14)
    b_b5_30, b_b5_62 = gl.split(b_b4_30)
    b_b5_1, b_b5_33 = gl.split(b_b4_1)
    b_b5_17, b_b5_49 = gl.split(b_b4_17)
    b_b5_9, b_b5_41 = gl.split(b_b4_9)
    b_b5_25, b_b5_57 = gl.split(b_b4_25)
    b_b5_5, b_b5_37 = gl.split(b_b4_5)
    b_b5_21, b_b5_53 = gl.split(b_b4_21)
    b_b5_13, b_b5_45 = gl.split(b_b4_13)
    b_b5_29, b_b5_61 = gl.split(b_b4_29)
    b_b5_3, b_b5_35 = gl.split(b_b4_3)
    b_b5_19, b_b5_51 = gl.split(b_b4_19)
    b_b5_11, b_b5_43 = gl.split(b_b4_11)
    b_b5_27, b_b5_59 = gl.split(b_b4_27)
    b_b5_7, b_b5_39 = gl.split(b_b4_7)
    b_b5_23, b_b5_55 = gl.split(b_b4_23)
    b_b5_15, b_b5_47 = gl.split(b_b4_15)
    b_b5_31, b_b5_63 = gl.split(b_b4_31)
    b0 = gl.convert_layout(
        (
            b_b5_0.to(gl.uint32)
            | (b_b5_1.to(gl.uint32) << 8)
            | (b_b5_2.to(gl.uint32) << 16)
            | (b_b5_3.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b1 = gl.convert_layout(
        (
            b_b5_4.to(gl.uint32)
            | (b_b5_5.to(gl.uint32) << 8)
            | (b_b5_6.to(gl.uint32) << 16)
            | (b_b5_7.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b2 = gl.convert_layout(
        (
            b_b5_8.to(gl.uint32)
            | (b_b5_9.to(gl.uint32) << 8)
            | (b_b5_10.to(gl.uint32) << 16)
            | (b_b5_11.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b3 = gl.convert_layout(
        (
            b_b5_12.to(gl.uint32)
            | (b_b5_13.to(gl.uint32) << 8)
            | (b_b5_14.to(gl.uint32) << 16)
            | (b_b5_15.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b4 = gl.convert_layout(
        (
            b_b5_16.to(gl.uint32)
            | (b_b5_17.to(gl.uint32) << 8)
            | (b_b5_18.to(gl.uint32) << 16)
            | (b_b5_19.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b5 = gl.convert_layout(
        (
            b_b5_20.to(gl.uint32)
            | (b_b5_21.to(gl.uint32) << 8)
            | (b_b5_22.to(gl.uint32) << 16)
            | (b_b5_23.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b6 = gl.convert_layout(
        (
            b_b5_24.to(gl.uint32)
            | (b_b5_25.to(gl.uint32) << 8)
            | (b_b5_26.to(gl.uint32) << 16)
            | (b_b5_27.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b7 = gl.convert_layout(
        (
            b_b5_28.to(gl.uint32)
            | (b_b5_29.to(gl.uint32) << 8)
            | (b_b5_30.to(gl.uint32) << 16)
            | (b_b5_31.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b8 = gl.convert_layout(
        (
            b_b5_32.to(gl.uint32)
            | (b_b5_33.to(gl.uint32) << 8)
            | (b_b5_34.to(gl.uint32) << 16)
            | (b_b5_35.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b9 = gl.convert_layout(
        (
            b_b5_36.to(gl.uint32)
            | (b_b5_37.to(gl.uint32) << 8)
            | (b_b5_38.to(gl.uint32) << 16)
            | (b_b5_39.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b10 = gl.convert_layout(
        (
            b_b5_40.to(gl.uint32)
            | (b_b5_41.to(gl.uint32) << 8)
            | (b_b5_42.to(gl.uint32) << 16)
            | (b_b5_43.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b11 = gl.convert_layout(
        (
            b_b5_44.to(gl.uint32)
            | (b_b5_45.to(gl.uint32) << 8)
            | (b_b5_46.to(gl.uint32) << 16)
            | (b_b5_47.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b12 = gl.convert_layout(
        (
            b_b5_48.to(gl.uint32)
            | (b_b5_49.to(gl.uint32) << 8)
            | (b_b5_50.to(gl.uint32) << 16)
            | (b_b5_51.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b13 = gl.convert_layout(
        (
            b_b5_52.to(gl.uint32)
            | (b_b5_53.to(gl.uint32) << 8)
            | (b_b5_54.to(gl.uint32) << 16)
            | (b_b5_55.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b14 = gl.convert_layout(
        (
            b_b5_56.to(gl.uint32)
            | (b_b5_57.to(gl.uint32) << 8)
            | (b_b5_58.to(gl.uint32) << 16)
            | (b_b5_59.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b15 = gl.convert_layout(
        (
            b_b5_60.to(gl.uint32)
            | (b_b5_61.to(gl.uint32) << 8)
            | (b_b5_62.to(gl.uint32) << 16)
            | (b_b5_63.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    result = gl.inline_asm_elementwise(
        asm="v_swmmac_f32_16x16x128_fp8_fp8 v[0:7], v[8:15], v[16:31], v[32:33]\ns_wait_alu depctr_va_vdst(0)",
        constraints="={v0},={v1},={v2},={v3},={v4},={v5},={v6},={v7},{v8},{v9},{v10},{v11},{v12},{v13},{v14},{v15},{v16},{v17},{v18},{v19},{v20},{v21},{v22},{v23},{v24},{v25},{v26},{v27},{v28},{v29},{v30},{v31},{v32},{v33},0,1,2,3,4,5,6,7",
        args=(
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
            metadata,
            metadata,
            acc_0_0,
            acc_0_1,
            acc_0_2,
            acc_0_3,
            acc_0_4,
            acc_0_5,
            acc_0_6,
            acc_0_7,
        ),
        dtype=(
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
        ),
        is_pure=True,
        pack=1,
    )
    acc_0_0 = result[0]
    acc_0_1 = result[1]
    acc_0_2 = result[2]
    acc_0_3 = result[3]
    acc_0_4 = result[4]
    acc_0_5 = result[5]
    acc_0_6 = result[6]
    acc_0_7 = result[7]
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vh[:, None] * 64 + vd[None, :] + 16,
        cache_modifier=".cg",
    )
    b = gl.permute(value.reshape(4, 2, 16, 16), (0, 2, 1, 3)).reshape(64, 32)
    b = gl.convert_layout(b, pack_layout).to(gl.uint8, bitcast=True)
    b_bits = gl.permute(b.reshape(2, 2, 2, 2, 2, 2, 32), (6, 0, 1, 2, 3, 4, 5))
    b_b0_0, b_b0_1 = gl.split(b_bits)
    b_b1_0, b_b1_2 = gl.split(b_b0_0)
    b_b1_1, b_b1_3 = gl.split(b_b0_1)
    b_b2_0, b_b2_4 = gl.split(b_b1_0)
    b_b2_2, b_b2_6 = gl.split(b_b1_2)
    b_b2_1, b_b2_5 = gl.split(b_b1_1)
    b_b2_3, b_b2_7 = gl.split(b_b1_3)
    b_b3_0, b_b3_8 = gl.split(b_b2_0)
    b_b3_4, b_b3_12 = gl.split(b_b2_4)
    b_b3_2, b_b3_10 = gl.split(b_b2_2)
    b_b3_6, b_b3_14 = gl.split(b_b2_6)
    b_b3_1, b_b3_9 = gl.split(b_b2_1)
    b_b3_5, b_b3_13 = gl.split(b_b2_5)
    b_b3_3, b_b3_11 = gl.split(b_b2_3)
    b_b3_7, b_b3_15 = gl.split(b_b2_7)
    b_b4_0, b_b4_16 = gl.split(b_b3_0)
    b_b4_8, b_b4_24 = gl.split(b_b3_8)
    b_b4_4, b_b4_20 = gl.split(b_b3_4)
    b_b4_12, b_b4_28 = gl.split(b_b3_12)
    b_b4_2, b_b4_18 = gl.split(b_b3_2)
    b_b4_10, b_b4_26 = gl.split(b_b3_10)
    b_b4_6, b_b4_22 = gl.split(b_b3_6)
    b_b4_14, b_b4_30 = gl.split(b_b3_14)
    b_b4_1, b_b4_17 = gl.split(b_b3_1)
    b_b4_9, b_b4_25 = gl.split(b_b3_9)
    b_b4_5, b_b4_21 = gl.split(b_b3_5)
    b_b4_13, b_b4_29 = gl.split(b_b3_13)
    b_b4_3, b_b4_19 = gl.split(b_b3_3)
    b_b4_11, b_b4_27 = gl.split(b_b3_11)
    b_b4_7, b_b4_23 = gl.split(b_b3_7)
    b_b4_15, b_b4_31 = gl.split(b_b3_15)
    b_b5_0, b_b5_32 = gl.split(b_b4_0)
    b_b5_16, b_b5_48 = gl.split(b_b4_16)
    b_b5_8, b_b5_40 = gl.split(b_b4_8)
    b_b5_24, b_b5_56 = gl.split(b_b4_24)
    b_b5_4, b_b5_36 = gl.split(b_b4_4)
    b_b5_20, b_b5_52 = gl.split(b_b4_20)
    b_b5_12, b_b5_44 = gl.split(b_b4_12)
    b_b5_28, b_b5_60 = gl.split(b_b4_28)
    b_b5_2, b_b5_34 = gl.split(b_b4_2)
    b_b5_18, b_b5_50 = gl.split(b_b4_18)
    b_b5_10, b_b5_42 = gl.split(b_b4_10)
    b_b5_26, b_b5_58 = gl.split(b_b4_26)
    b_b5_6, b_b5_38 = gl.split(b_b4_6)
    b_b5_22, b_b5_54 = gl.split(b_b4_22)
    b_b5_14, b_b5_46 = gl.split(b_b4_14)
    b_b5_30, b_b5_62 = gl.split(b_b4_30)
    b_b5_1, b_b5_33 = gl.split(b_b4_1)
    b_b5_17, b_b5_49 = gl.split(b_b4_17)
    b_b5_9, b_b5_41 = gl.split(b_b4_9)
    b_b5_25, b_b5_57 = gl.split(b_b4_25)
    b_b5_5, b_b5_37 = gl.split(b_b4_5)
    b_b5_21, b_b5_53 = gl.split(b_b4_21)
    b_b5_13, b_b5_45 = gl.split(b_b4_13)
    b_b5_29, b_b5_61 = gl.split(b_b4_29)
    b_b5_3, b_b5_35 = gl.split(b_b4_3)
    b_b5_19, b_b5_51 = gl.split(b_b4_19)
    b_b5_11, b_b5_43 = gl.split(b_b4_11)
    b_b5_27, b_b5_59 = gl.split(b_b4_27)
    b_b5_7, b_b5_39 = gl.split(b_b4_7)
    b_b5_23, b_b5_55 = gl.split(b_b4_23)
    b_b5_15, b_b5_47 = gl.split(b_b4_15)
    b_b5_31, b_b5_63 = gl.split(b_b4_31)
    b0 = gl.convert_layout(
        (
            b_b5_0.to(gl.uint32)
            | (b_b5_1.to(gl.uint32) << 8)
            | (b_b5_2.to(gl.uint32) << 16)
            | (b_b5_3.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b1 = gl.convert_layout(
        (
            b_b5_4.to(gl.uint32)
            | (b_b5_5.to(gl.uint32) << 8)
            | (b_b5_6.to(gl.uint32) << 16)
            | (b_b5_7.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b2 = gl.convert_layout(
        (
            b_b5_8.to(gl.uint32)
            | (b_b5_9.to(gl.uint32) << 8)
            | (b_b5_10.to(gl.uint32) << 16)
            | (b_b5_11.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b3 = gl.convert_layout(
        (
            b_b5_12.to(gl.uint32)
            | (b_b5_13.to(gl.uint32) << 8)
            | (b_b5_14.to(gl.uint32) << 16)
            | (b_b5_15.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b4 = gl.convert_layout(
        (
            b_b5_16.to(gl.uint32)
            | (b_b5_17.to(gl.uint32) << 8)
            | (b_b5_18.to(gl.uint32) << 16)
            | (b_b5_19.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b5 = gl.convert_layout(
        (
            b_b5_20.to(gl.uint32)
            | (b_b5_21.to(gl.uint32) << 8)
            | (b_b5_22.to(gl.uint32) << 16)
            | (b_b5_23.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b6 = gl.convert_layout(
        (
            b_b5_24.to(gl.uint32)
            | (b_b5_25.to(gl.uint32) << 8)
            | (b_b5_26.to(gl.uint32) << 16)
            | (b_b5_27.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b7 = gl.convert_layout(
        (
            b_b5_28.to(gl.uint32)
            | (b_b5_29.to(gl.uint32) << 8)
            | (b_b5_30.to(gl.uint32) << 16)
            | (b_b5_31.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b8 = gl.convert_layout(
        (
            b_b5_32.to(gl.uint32)
            | (b_b5_33.to(gl.uint32) << 8)
            | (b_b5_34.to(gl.uint32) << 16)
            | (b_b5_35.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b9 = gl.convert_layout(
        (
            b_b5_36.to(gl.uint32)
            | (b_b5_37.to(gl.uint32) << 8)
            | (b_b5_38.to(gl.uint32) << 16)
            | (b_b5_39.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b10 = gl.convert_layout(
        (
            b_b5_40.to(gl.uint32)
            | (b_b5_41.to(gl.uint32) << 8)
            | (b_b5_42.to(gl.uint32) << 16)
            | (b_b5_43.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b11 = gl.convert_layout(
        (
            b_b5_44.to(gl.uint32)
            | (b_b5_45.to(gl.uint32) << 8)
            | (b_b5_46.to(gl.uint32) << 16)
            | (b_b5_47.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b12 = gl.convert_layout(
        (
            b_b5_48.to(gl.uint32)
            | (b_b5_49.to(gl.uint32) << 8)
            | (b_b5_50.to(gl.uint32) << 16)
            | (b_b5_51.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b13 = gl.convert_layout(
        (
            b_b5_52.to(gl.uint32)
            | (b_b5_53.to(gl.uint32) << 8)
            | (b_b5_54.to(gl.uint32) << 16)
            | (b_b5_55.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b14 = gl.convert_layout(
        (
            b_b5_56.to(gl.uint32)
            | (b_b5_57.to(gl.uint32) << 8)
            | (b_b5_58.to(gl.uint32) << 16)
            | (b_b5_59.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b15 = gl.convert_layout(
        (
            b_b5_60.to(gl.uint32)
            | (b_b5_61.to(gl.uint32) << 8)
            | (b_b5_62.to(gl.uint32) << 16)
            | (b_b5_63.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    result = gl.inline_asm_elementwise(
        asm="v_swmmac_f32_16x16x128_fp8_fp8 v[0:7], v[8:15], v[16:31], v[32:33]\ns_wait_alu depctr_va_vdst(0)",
        constraints="={v0},={v1},={v2},={v3},={v4},={v5},={v6},={v7},{v8},{v9},{v10},{v11},{v12},{v13},{v14},{v15},{v16},{v17},{v18},{v19},{v20},{v21},{v22},{v23},{v24},{v25},{v26},{v27},{v28},{v29},{v30},{v31},{v32},{v33},0,1,2,3,4,5,6,7",
        args=(
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
            metadata,
            metadata,
            acc_1_0,
            acc_1_1,
            acc_1_2,
            acc_1_3,
            acc_1_4,
            acc_1_5,
            acc_1_6,
            acc_1_7,
        ),
        dtype=(
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
        ),
        is_pure=True,
        pack=1,
    )
    acc_1_0 = result[0]
    acc_1_1 = result[1]
    acc_1_2 = result[2]
    acc_1_3 = result[3]
    acc_1_4 = result[4]
    acc_1_5 = result[5]
    acc_1_6 = result[6]
    acc_1_7 = result[7]
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vh[:, None] * 64 + vd[None, :] + 32,
        cache_modifier=".cg",
    )
    b = gl.permute(value.reshape(4, 2, 16, 16), (0, 2, 1, 3)).reshape(64, 32)
    b = gl.convert_layout(b, pack_layout).to(gl.uint8, bitcast=True)
    b_bits = gl.permute(b.reshape(2, 2, 2, 2, 2, 2, 32), (6, 0, 1, 2, 3, 4, 5))
    b_b0_0, b_b0_1 = gl.split(b_bits)
    b_b1_0, b_b1_2 = gl.split(b_b0_0)
    b_b1_1, b_b1_3 = gl.split(b_b0_1)
    b_b2_0, b_b2_4 = gl.split(b_b1_0)
    b_b2_2, b_b2_6 = gl.split(b_b1_2)
    b_b2_1, b_b2_5 = gl.split(b_b1_1)
    b_b2_3, b_b2_7 = gl.split(b_b1_3)
    b_b3_0, b_b3_8 = gl.split(b_b2_0)
    b_b3_4, b_b3_12 = gl.split(b_b2_4)
    b_b3_2, b_b3_10 = gl.split(b_b2_2)
    b_b3_6, b_b3_14 = gl.split(b_b2_6)
    b_b3_1, b_b3_9 = gl.split(b_b2_1)
    b_b3_5, b_b3_13 = gl.split(b_b2_5)
    b_b3_3, b_b3_11 = gl.split(b_b2_3)
    b_b3_7, b_b3_15 = gl.split(b_b2_7)
    b_b4_0, b_b4_16 = gl.split(b_b3_0)
    b_b4_8, b_b4_24 = gl.split(b_b3_8)
    b_b4_4, b_b4_20 = gl.split(b_b3_4)
    b_b4_12, b_b4_28 = gl.split(b_b3_12)
    b_b4_2, b_b4_18 = gl.split(b_b3_2)
    b_b4_10, b_b4_26 = gl.split(b_b3_10)
    b_b4_6, b_b4_22 = gl.split(b_b3_6)
    b_b4_14, b_b4_30 = gl.split(b_b3_14)
    b_b4_1, b_b4_17 = gl.split(b_b3_1)
    b_b4_9, b_b4_25 = gl.split(b_b3_9)
    b_b4_5, b_b4_21 = gl.split(b_b3_5)
    b_b4_13, b_b4_29 = gl.split(b_b3_13)
    b_b4_3, b_b4_19 = gl.split(b_b3_3)
    b_b4_11, b_b4_27 = gl.split(b_b3_11)
    b_b4_7, b_b4_23 = gl.split(b_b3_7)
    b_b4_15, b_b4_31 = gl.split(b_b3_15)
    b_b5_0, b_b5_32 = gl.split(b_b4_0)
    b_b5_16, b_b5_48 = gl.split(b_b4_16)
    b_b5_8, b_b5_40 = gl.split(b_b4_8)
    b_b5_24, b_b5_56 = gl.split(b_b4_24)
    b_b5_4, b_b5_36 = gl.split(b_b4_4)
    b_b5_20, b_b5_52 = gl.split(b_b4_20)
    b_b5_12, b_b5_44 = gl.split(b_b4_12)
    b_b5_28, b_b5_60 = gl.split(b_b4_28)
    b_b5_2, b_b5_34 = gl.split(b_b4_2)
    b_b5_18, b_b5_50 = gl.split(b_b4_18)
    b_b5_10, b_b5_42 = gl.split(b_b4_10)
    b_b5_26, b_b5_58 = gl.split(b_b4_26)
    b_b5_6, b_b5_38 = gl.split(b_b4_6)
    b_b5_22, b_b5_54 = gl.split(b_b4_22)
    b_b5_14, b_b5_46 = gl.split(b_b4_14)
    b_b5_30, b_b5_62 = gl.split(b_b4_30)
    b_b5_1, b_b5_33 = gl.split(b_b4_1)
    b_b5_17, b_b5_49 = gl.split(b_b4_17)
    b_b5_9, b_b5_41 = gl.split(b_b4_9)
    b_b5_25, b_b5_57 = gl.split(b_b4_25)
    b_b5_5, b_b5_37 = gl.split(b_b4_5)
    b_b5_21, b_b5_53 = gl.split(b_b4_21)
    b_b5_13, b_b5_45 = gl.split(b_b4_13)
    b_b5_29, b_b5_61 = gl.split(b_b4_29)
    b_b5_3, b_b5_35 = gl.split(b_b4_3)
    b_b5_19, b_b5_51 = gl.split(b_b4_19)
    b_b5_11, b_b5_43 = gl.split(b_b4_11)
    b_b5_27, b_b5_59 = gl.split(b_b4_27)
    b_b5_7, b_b5_39 = gl.split(b_b4_7)
    b_b5_23, b_b5_55 = gl.split(b_b4_23)
    b_b5_15, b_b5_47 = gl.split(b_b4_15)
    b_b5_31, b_b5_63 = gl.split(b_b4_31)
    b0 = gl.convert_layout(
        (
            b_b5_0.to(gl.uint32)
            | (b_b5_1.to(gl.uint32) << 8)
            | (b_b5_2.to(gl.uint32) << 16)
            | (b_b5_3.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b1 = gl.convert_layout(
        (
            b_b5_4.to(gl.uint32)
            | (b_b5_5.to(gl.uint32) << 8)
            | (b_b5_6.to(gl.uint32) << 16)
            | (b_b5_7.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b2 = gl.convert_layout(
        (
            b_b5_8.to(gl.uint32)
            | (b_b5_9.to(gl.uint32) << 8)
            | (b_b5_10.to(gl.uint32) << 16)
            | (b_b5_11.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b3 = gl.convert_layout(
        (
            b_b5_12.to(gl.uint32)
            | (b_b5_13.to(gl.uint32) << 8)
            | (b_b5_14.to(gl.uint32) << 16)
            | (b_b5_15.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b4 = gl.convert_layout(
        (
            b_b5_16.to(gl.uint32)
            | (b_b5_17.to(gl.uint32) << 8)
            | (b_b5_18.to(gl.uint32) << 16)
            | (b_b5_19.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b5 = gl.convert_layout(
        (
            b_b5_20.to(gl.uint32)
            | (b_b5_21.to(gl.uint32) << 8)
            | (b_b5_22.to(gl.uint32) << 16)
            | (b_b5_23.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b6 = gl.convert_layout(
        (
            b_b5_24.to(gl.uint32)
            | (b_b5_25.to(gl.uint32) << 8)
            | (b_b5_26.to(gl.uint32) << 16)
            | (b_b5_27.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b7 = gl.convert_layout(
        (
            b_b5_28.to(gl.uint32)
            | (b_b5_29.to(gl.uint32) << 8)
            | (b_b5_30.to(gl.uint32) << 16)
            | (b_b5_31.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b8 = gl.convert_layout(
        (
            b_b5_32.to(gl.uint32)
            | (b_b5_33.to(gl.uint32) << 8)
            | (b_b5_34.to(gl.uint32) << 16)
            | (b_b5_35.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b9 = gl.convert_layout(
        (
            b_b5_36.to(gl.uint32)
            | (b_b5_37.to(gl.uint32) << 8)
            | (b_b5_38.to(gl.uint32) << 16)
            | (b_b5_39.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b10 = gl.convert_layout(
        (
            b_b5_40.to(gl.uint32)
            | (b_b5_41.to(gl.uint32) << 8)
            | (b_b5_42.to(gl.uint32) << 16)
            | (b_b5_43.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b11 = gl.convert_layout(
        (
            b_b5_44.to(gl.uint32)
            | (b_b5_45.to(gl.uint32) << 8)
            | (b_b5_46.to(gl.uint32) << 16)
            | (b_b5_47.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b12 = gl.convert_layout(
        (
            b_b5_48.to(gl.uint32)
            | (b_b5_49.to(gl.uint32) << 8)
            | (b_b5_50.to(gl.uint32) << 16)
            | (b_b5_51.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b13 = gl.convert_layout(
        (
            b_b5_52.to(gl.uint32)
            | (b_b5_53.to(gl.uint32) << 8)
            | (b_b5_54.to(gl.uint32) << 16)
            | (b_b5_55.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b14 = gl.convert_layout(
        (
            b_b5_56.to(gl.uint32)
            | (b_b5_57.to(gl.uint32) << 8)
            | (b_b5_58.to(gl.uint32) << 16)
            | (b_b5_59.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b15 = gl.convert_layout(
        (
            b_b5_60.to(gl.uint32)
            | (b_b5_61.to(gl.uint32) << 8)
            | (b_b5_62.to(gl.uint32) << 16)
            | (b_b5_63.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    result = gl.inline_asm_elementwise(
        asm="v_swmmac_f32_16x16x128_fp8_fp8 v[0:7], v[8:15], v[16:31], v[32:33]\ns_wait_alu depctr_va_vdst(0)",
        constraints="={v0},={v1},={v2},={v3},={v4},={v5},={v6},={v7},{v8},{v9},{v10},{v11},{v12},{v13},{v14},{v15},{v16},{v17},{v18},{v19},{v20},{v21},{v22},{v23},{v24},{v25},{v26},{v27},{v28},{v29},{v30},{v31},{v32},{v33},0,1,2,3,4,5,6,7",
        args=(
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
            metadata,
            metadata,
            acc_2_0,
            acc_2_1,
            acc_2_2,
            acc_2_3,
            acc_2_4,
            acc_2_5,
            acc_2_6,
            acc_2_7,
        ),
        dtype=(
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
        ),
        is_pure=True,
        pack=1,
    )
    acc_2_0 = result[0]
    acc_2_1 = result[1]
    acc_2_2 = result[2]
    acc_2_3 = result[3]
    acc_2_4 = result[4]
    acc_2_5 = result[5]
    acc_2_6 = result[6]
    acc_2_7 = result[7]
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vh[:, None] * 64 + vd[None, :] + 48,
        cache_modifier=".cg",
    )
    b = gl.permute(value.reshape(4, 2, 16, 16), (0, 2, 1, 3)).reshape(64, 32)
    b = gl.convert_layout(b, pack_layout).to(gl.uint8, bitcast=True)
    b_bits = gl.permute(b.reshape(2, 2, 2, 2, 2, 2, 32), (6, 0, 1, 2, 3, 4, 5))
    b_b0_0, b_b0_1 = gl.split(b_bits)
    b_b1_0, b_b1_2 = gl.split(b_b0_0)
    b_b1_1, b_b1_3 = gl.split(b_b0_1)
    b_b2_0, b_b2_4 = gl.split(b_b1_0)
    b_b2_2, b_b2_6 = gl.split(b_b1_2)
    b_b2_1, b_b2_5 = gl.split(b_b1_1)
    b_b2_3, b_b2_7 = gl.split(b_b1_3)
    b_b3_0, b_b3_8 = gl.split(b_b2_0)
    b_b3_4, b_b3_12 = gl.split(b_b2_4)
    b_b3_2, b_b3_10 = gl.split(b_b2_2)
    b_b3_6, b_b3_14 = gl.split(b_b2_6)
    b_b3_1, b_b3_9 = gl.split(b_b2_1)
    b_b3_5, b_b3_13 = gl.split(b_b2_5)
    b_b3_3, b_b3_11 = gl.split(b_b2_3)
    b_b3_7, b_b3_15 = gl.split(b_b2_7)
    b_b4_0, b_b4_16 = gl.split(b_b3_0)
    b_b4_8, b_b4_24 = gl.split(b_b3_8)
    b_b4_4, b_b4_20 = gl.split(b_b3_4)
    b_b4_12, b_b4_28 = gl.split(b_b3_12)
    b_b4_2, b_b4_18 = gl.split(b_b3_2)
    b_b4_10, b_b4_26 = gl.split(b_b3_10)
    b_b4_6, b_b4_22 = gl.split(b_b3_6)
    b_b4_14, b_b4_30 = gl.split(b_b3_14)
    b_b4_1, b_b4_17 = gl.split(b_b3_1)
    b_b4_9, b_b4_25 = gl.split(b_b3_9)
    b_b4_5, b_b4_21 = gl.split(b_b3_5)
    b_b4_13, b_b4_29 = gl.split(b_b3_13)
    b_b4_3, b_b4_19 = gl.split(b_b3_3)
    b_b4_11, b_b4_27 = gl.split(b_b3_11)
    b_b4_7, b_b4_23 = gl.split(b_b3_7)
    b_b4_15, b_b4_31 = gl.split(b_b3_15)
    b_b5_0, b_b5_32 = gl.split(b_b4_0)
    b_b5_16, b_b5_48 = gl.split(b_b4_16)
    b_b5_8, b_b5_40 = gl.split(b_b4_8)
    b_b5_24, b_b5_56 = gl.split(b_b4_24)
    b_b5_4, b_b5_36 = gl.split(b_b4_4)
    b_b5_20, b_b5_52 = gl.split(b_b4_20)
    b_b5_12, b_b5_44 = gl.split(b_b4_12)
    b_b5_28, b_b5_60 = gl.split(b_b4_28)
    b_b5_2, b_b5_34 = gl.split(b_b4_2)
    b_b5_18, b_b5_50 = gl.split(b_b4_18)
    b_b5_10, b_b5_42 = gl.split(b_b4_10)
    b_b5_26, b_b5_58 = gl.split(b_b4_26)
    b_b5_6, b_b5_38 = gl.split(b_b4_6)
    b_b5_22, b_b5_54 = gl.split(b_b4_22)
    b_b5_14, b_b5_46 = gl.split(b_b4_14)
    b_b5_30, b_b5_62 = gl.split(b_b4_30)
    b_b5_1, b_b5_33 = gl.split(b_b4_1)
    b_b5_17, b_b5_49 = gl.split(b_b4_17)
    b_b5_9, b_b5_41 = gl.split(b_b4_9)
    b_b5_25, b_b5_57 = gl.split(b_b4_25)
    b_b5_5, b_b5_37 = gl.split(b_b4_5)
    b_b5_21, b_b5_53 = gl.split(b_b4_21)
    b_b5_13, b_b5_45 = gl.split(b_b4_13)
    b_b5_29, b_b5_61 = gl.split(b_b4_29)
    b_b5_3, b_b5_35 = gl.split(b_b4_3)
    b_b5_19, b_b5_51 = gl.split(b_b4_19)
    b_b5_11, b_b5_43 = gl.split(b_b4_11)
    b_b5_27, b_b5_59 = gl.split(b_b4_27)
    b_b5_7, b_b5_39 = gl.split(b_b4_7)
    b_b5_23, b_b5_55 = gl.split(b_b4_23)
    b_b5_15, b_b5_47 = gl.split(b_b4_15)
    b_b5_31, b_b5_63 = gl.split(b_b4_31)
    b0 = gl.convert_layout(
        (
            b_b5_0.to(gl.uint32)
            | (b_b5_1.to(gl.uint32) << 8)
            | (b_b5_2.to(gl.uint32) << 16)
            | (b_b5_3.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b1 = gl.convert_layout(
        (
            b_b5_4.to(gl.uint32)
            | (b_b5_5.to(gl.uint32) << 8)
            | (b_b5_6.to(gl.uint32) << 16)
            | (b_b5_7.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b2 = gl.convert_layout(
        (
            b_b5_8.to(gl.uint32)
            | (b_b5_9.to(gl.uint32) << 8)
            | (b_b5_10.to(gl.uint32) << 16)
            | (b_b5_11.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b3 = gl.convert_layout(
        (
            b_b5_12.to(gl.uint32)
            | (b_b5_13.to(gl.uint32) << 8)
            | (b_b5_14.to(gl.uint32) << 16)
            | (b_b5_15.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b4 = gl.convert_layout(
        (
            b_b5_16.to(gl.uint32)
            | (b_b5_17.to(gl.uint32) << 8)
            | (b_b5_18.to(gl.uint32) << 16)
            | (b_b5_19.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b5 = gl.convert_layout(
        (
            b_b5_20.to(gl.uint32)
            | (b_b5_21.to(gl.uint32) << 8)
            | (b_b5_22.to(gl.uint32) << 16)
            | (b_b5_23.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b6 = gl.convert_layout(
        (
            b_b5_24.to(gl.uint32)
            | (b_b5_25.to(gl.uint32) << 8)
            | (b_b5_26.to(gl.uint32) << 16)
            | (b_b5_27.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b7 = gl.convert_layout(
        (
            b_b5_28.to(gl.uint32)
            | (b_b5_29.to(gl.uint32) << 8)
            | (b_b5_30.to(gl.uint32) << 16)
            | (b_b5_31.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b8 = gl.convert_layout(
        (
            b_b5_32.to(gl.uint32)
            | (b_b5_33.to(gl.uint32) << 8)
            | (b_b5_34.to(gl.uint32) << 16)
            | (b_b5_35.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b9 = gl.convert_layout(
        (
            b_b5_36.to(gl.uint32)
            | (b_b5_37.to(gl.uint32) << 8)
            | (b_b5_38.to(gl.uint32) << 16)
            | (b_b5_39.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b10 = gl.convert_layout(
        (
            b_b5_40.to(gl.uint32)
            | (b_b5_41.to(gl.uint32) << 8)
            | (b_b5_42.to(gl.uint32) << 16)
            | (b_b5_43.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b11 = gl.convert_layout(
        (
            b_b5_44.to(gl.uint32)
            | (b_b5_45.to(gl.uint32) << 8)
            | (b_b5_46.to(gl.uint32) << 16)
            | (b_b5_47.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b12 = gl.convert_layout(
        (
            b_b5_48.to(gl.uint32)
            | (b_b5_49.to(gl.uint32) << 8)
            | (b_b5_50.to(gl.uint32) << 16)
            | (b_b5_51.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b13 = gl.convert_layout(
        (
            b_b5_52.to(gl.uint32)
            | (b_b5_53.to(gl.uint32) << 8)
            | (b_b5_54.to(gl.uint32) << 16)
            | (b_b5_55.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b14 = gl.convert_layout(
        (
            b_b5_56.to(gl.uint32)
            | (b_b5_57.to(gl.uint32) << 8)
            | (b_b5_58.to(gl.uint32) << 16)
            | (b_b5_59.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    b15 = gl.convert_layout(
        (
            b_b5_60.to(gl.uint32)
            | (b_b5_61.to(gl.uint32) << 8)
            | (b_b5_62.to(gl.uint32) << 16)
            | (b_b5_63.to(gl.uint32) << 24)
        ).to(gl.int32),
        lane_layout,
    )
    result = gl.inline_asm_elementwise(
        asm="v_swmmac_f32_16x16x128_fp8_fp8 v[0:7], v[8:15], v[16:31], v[32:33]\ns_wait_alu depctr_va_vdst(0)",
        constraints="={v0},={v1},={v2},={v3},={v4},={v5},={v6},={v7},{v8},{v9},{v10},{v11},{v12},{v13},{v14},{v15},{v16},{v17},{v18},{v19},{v20},{v21},{v22},{v23},{v24},{v25},{v26},{v27},{v28},{v29},{v30},{v31},{v32},{v33},0,1,2,3,4,5,6,7",
        args=(
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
            metadata,
            metadata,
            acc_3_0,
            acc_3_1,
            acc_3_2,
            acc_3_3,
            acc_3_4,
            acc_3_5,
            acc_3_6,
            acc_3_7,
        ),
        dtype=(
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
            gl.float32,
        ),
        is_pure=True,
        pack=1,
    )
    acc_3_0 = result[0]
    acc_3_1 = result[1]
    acc_3_2 = result[2]
    acc_3_3 = result[3]
    acc_3_4 = result[4]
    acc_3_5 = result[5]
    acc_3_6 = result[6]
    acc_3_7 = result[7]
    gl.store(Output + (lane // 16 * 8 + 0) * 64 + lane % 16 + 0, acc_0_0)
    gl.store(Output + (lane // 16 * 8 + 1) * 64 + lane % 16 + 0, acc_0_1)
    gl.store(Output + (lane // 16 * 8 + 2) * 64 + lane % 16 + 0, acc_0_2)
    gl.store(Output + (lane // 16 * 8 + 3) * 64 + lane % 16 + 0, acc_0_3)
    gl.store(Output + (lane // 16 * 8 + 4) * 64 + lane % 16 + 0, acc_0_4)
    gl.store(Output + (lane // 16 * 8 + 5) * 64 + lane % 16 + 0, acc_0_5)
    gl.store(Output + (lane // 16 * 8 + 6) * 64 + lane % 16 + 0, acc_0_6)
    gl.store(Output + (lane // 16 * 8 + 7) * 64 + lane % 16 + 0, acc_0_7)
    gl.store(Output + (lane // 16 * 8 + 0) * 64 + lane % 16 + 16, acc_1_0)
    gl.store(Output + (lane // 16 * 8 + 1) * 64 + lane % 16 + 16, acc_1_1)
    gl.store(Output + (lane // 16 * 8 + 2) * 64 + lane % 16 + 16, acc_1_2)
    gl.store(Output + (lane // 16 * 8 + 3) * 64 + lane % 16 + 16, acc_1_3)
    gl.store(Output + (lane // 16 * 8 + 4) * 64 + lane % 16 + 16, acc_1_4)
    gl.store(Output + (lane // 16 * 8 + 5) * 64 + lane % 16 + 16, acc_1_5)
    gl.store(Output + (lane // 16 * 8 + 6) * 64 + lane % 16 + 16, acc_1_6)
    gl.store(Output + (lane // 16 * 8 + 7) * 64 + lane % 16 + 16, acc_1_7)
    gl.store(Output + (lane // 16 * 8 + 0) * 64 + lane % 16 + 32, acc_2_0)
    gl.store(Output + (lane // 16 * 8 + 1) * 64 + lane % 16 + 32, acc_2_1)
    gl.store(Output + (lane // 16 * 8 + 2) * 64 + lane % 16 + 32, acc_2_2)
    gl.store(Output + (lane // 16 * 8 + 3) * 64 + lane % 16 + 32, acc_2_3)
    gl.store(Output + (lane // 16 * 8 + 4) * 64 + lane % 16 + 32, acc_2_4)
    gl.store(Output + (lane // 16 * 8 + 5) * 64 + lane % 16 + 32, acc_2_5)
    gl.store(Output + (lane // 16 * 8 + 6) * 64 + lane % 16 + 32, acc_2_6)
    gl.store(Output + (lane // 16 * 8 + 7) * 64 + lane % 16 + 32, acc_2_7)
    gl.store(Output + (lane // 16 * 8 + 0) * 64 + lane % 16 + 48, acc_3_0)
    gl.store(Output + (lane // 16 * 8 + 1) * 64 + lane % 16 + 48, acc_3_1)
    gl.store(Output + (lane // 16 * 8 + 2) * 64 + lane % 16 + 48, acc_3_2)
    gl.store(Output + (lane // 16 * 8 + 3) * 64 + lane % 16 + 48, acc_3_3)
    gl.store(Output + (lane // 16 * 8 + 4) * 64 + lane % 16 + 48, acc_3_4)
    gl.store(Output + (lane // 16 * 8 + 5) * 64 + lane % 16 + 48, acc_3_5)
    gl.store(Output + (lane // 16 * 8 + 6) * 64 + lane % 16 + 48, acc_3_6)
    gl.store(Output + (lane // 16 * 8 + 7) * 64 + lane % 16 + 48, acc_3_7)


@g.jit
def bundled_sparse_pv(P, Value, C, Output, STRIDE_BYTES: gl.constexpr):
    score_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
    rows = gl.arange(0, 16, layout=gl.SliceLayout(1, score_layout))
    tokens = gl.arange(0, 64, layout=gl.SliceLayout(0, score_layout))
    P8 = gl.load(P + rows[:, None] * 64 + tokens[None, :])
    acc = gl.load(C + rows[:, None] * 64 + tokens[None, :])
    pack_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 1], [0, 1])
    a = gl.permute(P8.reshape(16, 4, 2, 8), (1, 3, 2, 0)).reshape(32, 32)
    a = gl.convert_layout(a, pack_layout)
    c = gl.permute(acc.reshape(2, 8, 4, 16), (2, 1, 0, 3)).reshape(32, 32)
    c = gl.convert_layout(c, pack_layout)
    lanes = gl.arange(0, 32, layout=gl.SliceLayout(0, pack_layout))
    metadata = gl.where(lanes % 16 < 8, 0x44, 0xEE).to(gl.uint8)[None, :]
    metadata, unused = gl.broadcast(
        metadata, gl.full([32, 32], 0, gl.uint8, pack_layout)
    )
    blocked: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [1, 1], [1, 0])
    vc = gl.arange(0, 128, layout=gl.SliceLayout(1, blocked))
    vd = gl.arange(0, 16, layout=gl.SliceLayout(0, blocked))
    vt = 2 * (vc // 4) + vc % 2
    vh = (vc // 2) % 2
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vh[:, None] * 64 + vd[None, :] + 0,
        cache_modifier=".cg",
    )
    b = gl.permute(value.reshape(4, 2, 16, 16), (0, 2, 1, 3)).reshape(64, 32)
    b = gl.convert_layout(b, pack_layout)
    b_split = gl.permute(b.reshape(2, 32, 32), (1, 2, 0))
    blo0, bhi0 = gl.split(b_split)
    blo0 = gl.convert_layout(blo0, pack_layout)
    bhi0 = gl.convert_layout(bhi0, pack_layout)
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vh[:, None] * 64 + vd[None, :] + 16,
        cache_modifier=".cg",
    )
    b = gl.permute(value.reshape(4, 2, 16, 16), (0, 2, 1, 3)).reshape(64, 32)
    b = gl.convert_layout(b, pack_layout)
    b_split = gl.permute(b.reshape(2, 32, 32), (1, 2, 0))
    blo1, bhi1 = gl.split(b_split)
    blo1 = gl.convert_layout(blo1, pack_layout)
    bhi1 = gl.convert_layout(bhi1, pack_layout)
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vh[:, None] * 64 + vd[None, :] + 32,
        cache_modifier=".cg",
    )
    b = gl.permute(value.reshape(4, 2, 16, 16), (0, 2, 1, 3)).reshape(64, 32)
    b = gl.convert_layout(b, pack_layout)
    b_split = gl.permute(b.reshape(2, 32, 32), (1, 2, 0))
    blo2, bhi2 = gl.split(b_split)
    blo2 = gl.convert_layout(blo2, pack_layout)
    bhi2 = gl.convert_layout(bhi2, pack_layout)
    value = gl.load(
        Value + vt[:, None] * STRIDE_BYTES + vh[:, None] * 64 + vd[None, :] + 48,
        cache_modifier=".cg",
    )
    b = gl.permute(value.reshape(4, 2, 16, 16), (0, 2, 1, 3)).reshape(64, 32)
    b = gl.convert_layout(b, pack_layout)
    b_split = gl.permute(b.reshape(2, 32, 32), (1, 2, 0))
    blo3, bhi3 = gl.split(b_split)
    blo3 = gl.convert_layout(blo3, pack_layout)
    bhi3 = gl.convert_layout(bhi3, pack_layout)
    packed_acc = gl.inline_asm_elementwise(
        asm="v_swmmac_f32_16x16x128_fp8_fp8 v[0:7], v[32:39], v[40:55], v[104:105]\nv_swmmac_f32_16x16x128_fp8_fp8 v[8:15], v[32:39], v[56:71], v[104:105]\nv_swmmac_f32_16x16x128_fp8_fp8 v[16:23], v[32:39], v[72:87], v[104:105]\nv_swmmac_f32_16x16x128_fp8_fp8 v[24:31], v[32:39], v[88:103], v[104:105]\ns_wait_alu depctr_va_vdst(0)",
        constraints="={v0},={v1},={v2},={v3},={v4},={v5},={v6},={v7},={v8},={v9},={v10},={v11},={v12},={v13},={v14},={v15},={v16},={v17},={v18},={v19},={v20},={v21},={v22},={v23},={v24},={v25},={v26},={v27},={v28},={v29},={v30},={v31},{v32},{v33},{v34},{v35},{v36},{v37},{v38},{v39},{v40},{v41},{v42},{v43},{v44},{v45},{v46},{v47},{v48},{v49},{v50},{v51},{v52},{v53},{v54},{v55},{v56},{v57},{v58},{v59},{v60},{v61},{v62},{v63},{v64},{v65},{v66},{v67},{v68},{v69},{v70},{v71},{v72},{v73},{v74},{v75},{v76},{v77},{v78},{v79},{v80},{v81},{v82},{v83},{v84},{v85},{v86},{v87},{v88},{v89},{v90},{v91},{v92},{v93},{v94},{v95},{v96},{v97},{v98},{v99},{v100},{v101},{v102},{v103},{v104},{v105},{v106},{v107},{v108},{v109},{v110},{v111},0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31",
        args=(a, blo0, bhi0, blo1, bhi1, blo2, bhi2, blo3, bhi3, metadata, c),
        dtype=gl.float32,
        is_pure=True,
        pack=32,
    )
    acc = gl.permute(packed_acc.reshape(4, 8, 2, 16), (2, 1, 0, 3)).reshape(16, 64)
    acc = gl.convert_layout(acc, score_layout)
    gl.store(Output + rows[:, None] * 64 + tokens[None, :], acc)
