"""BRIEF v1 + Amendment1: bounded register fragments for a unit-only probe.

Raw sparse lane/metadata semantics require native tests. No serving path
imports these fragments. Each launch uses one wave and fixed-size buffers.
"""

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl


@g.jit
def raw_dense(A, B, C, Output):
    lane = gl.arange(0, 32, layout=gl.BlockedLayout([1], [32], [1], [0]))
    result = gl.inline_asm_elementwise(
        # Inline assembly hides the matrix instruction's result dependency
        # from LLVM. Wait before the compiler consumes/stores its outputs.
        asm="v_wmma_f32_16x16x128_fp8_fp8 v[0:7], v[8:23], v[24:39], v[0:7]\n"
        "s_wait_alu depctr_va_vdst(0)",
        constraints="={v0},={v1},={v2},={v3},={v4},={v5},={v6},={v7},{v8},{v9},{v10},{v11},{v12},{v13},{v14},{v15},{v16},{v17},{v18},{v19},{v20},{v21},{v22},{v23},{v24},{v25},{v26},{v27},{v28},{v29},{v30},{v31},{v32},{v33},{v34},{v35},{v36},{v37},{v38},{v39},0,1,2,3,4,5,6,7",
        args=(
            gl.load(A + lane + 0),
            gl.load(A + lane + 32),
            gl.load(A + lane + 64),
            gl.load(A + lane + 96),
            gl.load(A + lane + 128),
            gl.load(A + lane + 160),
            gl.load(A + lane + 192),
            gl.load(A + lane + 224),
            gl.load(A + lane + 256),
            gl.load(A + lane + 288),
            gl.load(A + lane + 320),
            gl.load(A + lane + 352),
            gl.load(A + lane + 384),
            gl.load(A + lane + 416),
            gl.load(A + lane + 448),
            gl.load(A + lane + 480),
            gl.load(B + lane + 0),
            gl.load(B + lane + 32),
            gl.load(B + lane + 64),
            gl.load(B + lane + 96),
            gl.load(B + lane + 128),
            gl.load(B + lane + 160),
            gl.load(B + lane + 192),
            gl.load(B + lane + 224),
            gl.load(B + lane + 256),
            gl.load(B + lane + 288),
            gl.load(B + lane + 320),
            gl.load(B + lane + 352),
            gl.load(B + lane + 384),
            gl.load(B + lane + 416),
            gl.load(B + lane + 448),
            gl.load(B + lane + 480),
            gl.load(C + lane + 0),
            gl.load(C + lane + 32),
            gl.load(C + lane + 64),
            gl.load(C + lane + 96),
            gl.load(C + lane + 128),
            gl.load(C + lane + 160),
            gl.load(C + lane + 192),
            gl.load(C + lane + 224),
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
    gl.store(Output + lane + 0, result[0])
    gl.store(Output + lane + 32, result[1])
    gl.store(Output + lane + 64, result[2])
    gl.store(Output + lane + 96, result[3])
    gl.store(Output + lane + 128, result[4])
    gl.store(Output + lane + 160, result[5])
    gl.store(Output + lane + 192, result[6])
    gl.store(Output + lane + 224, result[7])


@g.jit
def raw_sparse(A, B, C, Metadata, Output):
    lane = gl.arange(0, 32, layout=gl.BlockedLayout([1], [32], [1], [0]))
    result = gl.inline_asm_elementwise(
        asm="v_swmmac_f32_16x16x128_fp8_fp8 v[0:7], v[8:15], v[16:31], v[32:33]\n"
        "s_wait_alu depctr_va_vdst(0)",
        constraints="={v0},={v1},={v2},={v3},={v4},={v5},={v6},={v7},{v8},{v9},{v10},{v11},{v12},{v13},{v14},{v15},{v16},{v17},{v18},{v19},{v20},{v21},{v22},{v23},{v24},{v25},{v26},{v27},{v28},{v29},{v30},{v31},{v32},{v33},0,1,2,3,4,5,6,7",
        args=(
            gl.load(A + lane + 0),
            gl.load(A + lane + 32),
            gl.load(A + lane + 64),
            gl.load(A + lane + 96),
            gl.load(A + lane + 128),
            gl.load(A + lane + 160),
            gl.load(A + lane + 192),
            gl.load(A + lane + 224),
            gl.load(B + lane + 0),
            gl.load(B + lane + 32),
            gl.load(B + lane + 64),
            gl.load(B + lane + 96),
            gl.load(B + lane + 128),
            gl.load(B + lane + 160),
            gl.load(B + lane + 192),
            gl.load(B + lane + 224),
            gl.load(B + lane + 256),
            gl.load(B + lane + 288),
            gl.load(B + lane + 320),
            gl.load(B + lane + 352),
            gl.load(B + lane + 384),
            gl.load(B + lane + 416),
            gl.load(B + lane + 448),
            gl.load(B + lane + 480),
            gl.load(Metadata + lane + 0),
            gl.load(Metadata + lane + 32),
            gl.load(C + lane + 0),
            gl.load(C + lane + 32),
            gl.load(C + lane + 64),
            gl.load(C + lane + 96),
            gl.load(C + lane + 128),
            gl.load(C + lane + 160),
            gl.load(C + lane + 192),
            gl.load(C + lane + 224),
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
    gl.store(Output + lane + 0, result[0])
    gl.store(Output + lane + 32, result[1])
    gl.store(Output + lane + 64, result[2])
    gl.store(Output + lane + 96, result[3])
    gl.store(Output + lane + 128, result[4])
    gl.store(Output + lane + 160, result[5])
    gl.store(Output + lane + 192, result[6])
    gl.store(Output + lane + 224, result[7])


@g.jit
def typed_dense(A, B, C, Output):
    layout: gl.constexpr = gl.amd.AMDWMMALayout(3, False, [], [], [16, 16, 128])
    blocked: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
    rows = gl.arange(0, 16, layout=gl.SliceLayout(1, blocked))
    ks = gl.arange(0, 128, layout=gl.SliceLayout(0, blocked))
    a = gl.load(A + rows[:, None] * 128 + ks[None, :])
    a = gl.convert_layout(a, gl.DotOperandLayout(0, layout, k_width=16))
    bk = gl.arange(0, 128, layout=gl.SliceLayout(1, blocked))
    columns = gl.arange(0, 16, layout=gl.SliceLayout(0, blocked))
    b = gl.load(B + bk[:, None] * 16 + columns[None, :])
    b = gl.convert_layout(b, gl.DotOperandLayout(1, layout, k_width=16))
    out_rows = gl.arange(0, 16, layout=gl.SliceLayout(1, layout))
    out_cols = gl.arange(0, 16, layout=gl.SliceLayout(0, layout))
    offsets = out_rows[:, None] * 16 + out_cols[None, :]
    acc = gl.load(C + offsets)
    result = gl.amd.gfx1250.wmma(a, b, acc)
    gl.store(Output + offsets, result)
