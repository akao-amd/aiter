# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Device helpers of the gfx1250 MegaMoE TP kernel: raw-address global access, LDS
words, grid / cross-rank synchronization and the MXFP4 row quantizer.

Memory ordering uses the LLVM AMDGPU memory model (scoped fences, atomics): agent
scope between the CTAs of one GPU (its XCDs do not share an L2), system scope
("one-as") for the peers' symmetric memory reached over xGMI."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..buffer_ops import buffer_store, create_buffer_resource_from_addr
from ..quant_utils import emit_mx_e8m0_scale
from .config import WAVE as WAVE_W
from .config import DEADLINE, LINE, SYNC_FLAG, SYNC_GS, SYNC_TOP

MONO = fx.AtomicOrdering.Monotonic
AGENT = fx.rocdl.SyncScope.Agent
SYS = fx.rocdl.SyncScope.OneAs


# Device-scope release (global_wb SCOPE_DEV: a whole-L2 writeback) at the grid syncs
# and the per-m-tile signals is off by default: the stale-data stress (scripts/
# stress_mm.py: alternating inputs, back-to-back launches) passes without it on
# gfx1250 and it costs ~10 us at small M. MEGA_DEV_WB=1 restores it. Acquires
# (global_inv) and system-scope releases stay.
# perf experiments (MEGA_EXP="a+b"): nosys: no system-scope writeback; noacq: no
# device-scope invalidate (both currently hit an assembler error)
_EXP = set(__import__("os").environ.get("MEGA_EXP", "").split("+"))
if __import__("os").environ.get("MEGA_DEV_WB", "0") != "1":
    _EXP.add("nofence")
_EXP_NOFENCE = "nofence" in _EXP
# s_sleep units (64 clocks each) between spin polls (MEGA_SPIN_SLEEP)
SPIN_SLEEP = int(__import__("os").environ.get("MEGA_SPIN_SLEEP", "1"))


def i32(v):
    return fx.Int32(v)


def i64(v):
    return fx.Int64(v)


def uni(v):
    """Wave-uniform copy of an i32 (readfirstlane)."""
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))


def rdlane(v, j):
    """Lane j's copy of an i32 (readlane; j an int or a wave-uniform i32)."""
    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(v), j))


# gfx12 buffer cache policy: scope SYS (bits 4:3) -> the store writes through to
# system coherence; once the store counter retires it a peer reads it over xGMI
# without a system-scope writeback of the whole cache
CPOL_SYS = 3 << 3


def st_sys_wt(base, off, v):
    """System-scope write-through store of v (a vector / scalar) at base + off (base
    wave-uniform: the buffer descriptor's, off a per-lane byte offset)."""
    rsrc = create_buffer_resource_from_addr(uni64(base).ir_value())
    buffer_store(v, rsrc, fx.Int32(off), cache_modifier=CPOL_SYS, offset_is_bytes=True)


def sys_rsrc(base):
    """The buffer descriptor of a run of st_sys_wt_r stores at the wave-uniform base. Made
    once for the run: st_sys_wt remakes it per store, and rewriting its SGPRs (or exec: a
    lane mask, or a store's data VGPRs) between two stores waits for every store in flight
    (s_wait_xcnt): over xGMI ~0.1 us each with a few in flight, ~1 us each with ~200 (the
    sh8 AG row: 127 us)."""
    return create_buffer_resource_from_addr(uni64(base).ir_value())


def st_sys_wt_r(rsrc, off, v):
    """st_sys_wt with the descriptor of sys_rsrc."""
    buffer_store(v, rsrc, fx.Int32(off), cache_modifier=CPOL_SYS, offset_is_bytes=True)


def uni64(v):
    v = fx.Int64(v)
    lo = uni(fx.Int32(v & fx.Int64(0xFFFFFFFF)))
    hi = uni(fx.Int32(v >> 32))
    return (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def gptr(addr, dtype=fx.Int32, align=4):
    ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, align)
    return fx.inttoptr(ty, fx.Int64(addr))


def ld_i32(addr):
    return fx.Int32(fx.generic_load(gptr(addr)))


def ld_f32(addr):
    return fx.Float32(fx.generic_load(gptr(addr, fx.Float32)))


def st_i32(addr, v):
    fx.generic_store(gptr(addr), fx.Int32(v))


def st_i8(addr, v):
    fx.generic_store(gptr(addr, fx.Int8, 1), fx.Int8(v))


def ld_v2(addr):
    """8 B global load (2 x i32)."""
    return fx.Vector(fx.generic_load(gptr(addr, fx.Int32, 8), count=2))


def st_v2(addr, v):
    fx.generic_store(gptr(addr, fx.Int32, 8), fx.Vector(v))


def ld_u8(addr):
    return fx.Int32(fx.generic_load(gptr(addr, fx.Int8, 1))) & i32(0xFF)


def ld_v4(addr):
    """16 B global load (4 x i32)."""
    return fx.Vector(fx.generic_load(gptr(addr, fx.Int32, 16), count=4))


def st_v4(addr, v):
    fx.generic_store(gptr(addr, fx.Int32, 16), fx.Vector(v))


def ld_agent(addr):
    return fx.Int32(
        fx.generic_load(gptr(addr), memory_order=MONO, syncscope=AGENT, volatile=True)
    )


# Kernel code prefetch (ROCm/aiter#7827, #7921): a launch preloads only the first ~32 KiB
# of a kernel; the rest is fetched line by line when reached, and another large kernel
# can evict it between launches. s_prefetch_inst is a no-op unless MODE.SCALAR_PREFETCH_EN
# is set, which a wave only starts with when it is the first of its program on the WGP.
KERNEL_PREFETCH_MAX_BYTES = 56 * 1024  # one s_prefetch_inst: <= 32 lines of 128 B; 64 KB I$
_HWREG_MODE_SCALAR_PREFETCH_EN = 1 | (24 << 6)  # hwreg(HW_REG_MODE, 24, 1)


def prefetch_kernel_code(num_waves, func_index=0):
    """Prefetch this kernel's code (its first 56 KiB) into the instruction cache, each wave
    every num_waves-th 4 KiB. Raw ops: FlyDSL has no s_setreg / s_prefetch_inst / code-size
    wrapper (the function's end is only known to the assembler, as .Lfunc_end<index>)."""
    from flydsl._mlir.dialects import llvm as _llvm

    def asm(res, text):
        return _llvm.InlineAsmOp(res=res, operands_=[], asm_string=text, constraints="=s",
                                 has_side_effects=True, is_align_stack=False).res

    _llvm.call_intrinsic(None, "llvm.amdgcn.s.setreg",
                         [fx.Int32(_HWREG_MODE_SCALAR_PREFETCH_EN).ir_value(),
                          fx.Int32(1).ir_value()], [], [])
    label = f".Lkprefetch{func_index}"
    start = fx.Int64(asm(T.i64, f"{label}:\ns_getpc_b64 $0")) - 4
    size = fx.Int32(asm(T.i32, f"s_mov_b32 $0, .Lfunc_end{func_index}-{label}"))
    cap = fx.Int32(KERNEL_PREFETCH_MAX_BYTES)
    span = (size < cap).select(size, cap)
    last_line = ((span - 1) >> 7) << 7
    wave = fx.Int32(rocdl.wave_id())
    chunks = KERNEL_PREFETCH_MAX_BYTES >> 12
    for i in range_constexpr(-(-chunks // num_waves)):
        off = (fx.Int32(i * num_waves) + wave) << 12
        off = (off < last_line).select(off, last_line)  # past the end: the last line again
        lines = (span - off + 127) >> 7
        lines = (lines < 32).select(lines, fx.Int32(32)) - 1
        ptr = _llvm.IntToPtrOp(_llvm.PointerType.get(address_space=1),
                               (start + fx.Int64(off)).ir_value()).result
        _llvm.call_intrinsic(None, "llvm.amdgcn.s.prefetch.inst.p1", [ptr, lines.ir_value()], [], [])


def ld_sys64(addr):
    """8 B system-scope load (monotonic, volatile: not cached in the L2, not hoisted out
    of a spin): an LL item (low word data, high word the writer's epoch)"""
    return fx.Int64(
        fx.generic_load(gptr(addr, fx.Int64, 8), memory_order=MONO, syncscope=SYS, volatile=True)
    )


def ld_sys(addr):
    return fx.Int32(
        fx.generic_load(gptr(addr), memory_order=MONO, syncscope=SYS, volatile=True)
    )


def st_sys_rel(addr, v):
    fx.generic_store(
        gptr(addr), fx.Int32(v), memory_order=fx.AtomicOrdering.Release, syncscope=SYS
    )


def st_agent(addr, v):
    """Agent-scope (write-through) store: no L2-resident copy outlives the launch."""
    fx.generic_store(gptr(addr), fx.Int32(v), memory_order=MONO, syncscope=AGENT)


def st_agent_rel(addr, v):
    fx.generic_store(
        gptr(addr), fx.Int32(v), memory_order=fx.AtomicOrdering.Release, syncscope=AGENT
    )


def add_sys(addr, v):
    """System-scope atomic add (a peer's memory over xGMI)."""
    return fx.Int32(fx.atomic_add(gptr(addr), fx.Int32(v), syncscope=SYS))


def st_sys(addr, v):
    fx.generic_store(gptr(addr), fx.Int32(v), memory_order=MONO, syncscope=SYS)


def add_agent(addr, v):
    return fx.Int32(fx.atomic_add(gptr(addr), fx.Int32(v), syncscope=AGENT))


def fence(order, scope):
    fx.memory_fence(ordering=order, syncscope=scope)


# (experiment copy) MEGA_STATIC_NOFORCE=1: the static path's forced device-scope releases
# follow the default (off, as on the legacy path). MEGA_STATIC_NOACQ=1: no device-scope acquire.
_STATIC_NOFORCE = __import__("os").environ.get("MEGA_STATIC_NOFORCE", "0") == "1"
_STATIC_NOACQ = __import__("os").environ.get("MEGA_STATIC_NOACQ", "0") == "1"


def rel_agent(force=False):
    if (force and not _STATIC_NOFORCE) or "nofence" not in _EXP:
        fence(fx.AtomicOrdering.Release, AGENT)


def acq_agent():
    if "noacq" not in _EXP and not _STATIC_NOACQ:
        fence(fx.AtomicOrdering.Acquire, AGENT)


def rel_sys():
    if "nosys" not in _EXP:
        fence(fx.AtomicOrdering.Release, SYS)


def acq_sys():
    fence(fx.AtomicOrdering.Acquire, SYS)


# Device / system scope fences write back / invalidate the L2 (global_wb / global_inv),
# which serializes across the ~1000 CTAs: a CTA meets at workgroup scope (all waves'
# accesses complete, s_barrier) and only thread 0 runs the wide fence (cumulative).
WG = fx.rocdl.SyncScope.Workgroup


def rel_wg():
    fence(fx.AtomicOrdering.Release, WG)


def acq_wg():
    fence(fx.AtomicOrdering.Acquire, WG)


def wait_stores():
    """This wave's stores complete (s_wait_storecnt 0): a workgroup-scope release without
    its wait for the loads in flight."""
    from flydsl._mlir.dialects import llvm as _llvm

    _llvm.InlineAsmOp(res=None, operands_=[], asm_string="s_wait_storecnt 0x0", constraints="",
                      has_side_effects=True, is_align_stack=False)


# ---- LDS words (one byte arena, addressed by i32 byte offsets) ----
def _lp(addr, dtype=fx.Int32, align=4):
    ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Shared, align)
    return fx.inttoptr(ty, fx.Int32(addr))


def lds_ld(addr):
    return fx.Int32(fx.ptr_load(_lp(addr)))


def lds_st(addr, v):
    fx.ptr_store(fx.Int32(v), _lp(addr))


def lds_add(addr, v):
    return fx.Int32(fx.atomic_add(_lp(addr), fx.Int32(v), syncscope="workgroup"))


# ---- time / waits ----
def device_trap():
    """Abort the dispatch so graph consumers cannot use a failed partial."""
    from flydsl._mlir.dialects import llvm as _llvm

    # FlyDSL has no typed trap API. Match the existing communication helper:
    # llvm.trap lowers to s_trap 2 on AMDGPU and surfaces a dispatch failure.
    _llvm.InlineAsmOp(None, [], "s_trap 2", "", has_side_effects=True)


def now():
    from flydsl._mlir.dialects import llvm as _llvm

    return fx.Int64(
        _llvm.call_intrinsic(T.i64, "llvm.readsteadycounter", [], [], [])
    )


def before(cur, target):
    """cur has not reached target (serial-number order, wrap-safe for int32)."""
    return (fx.Int32(cur) - fx.Int32(target)) < i32(0)


@flyc.jit
def spin_agent(addr, target, err_addr, err_bit, trap_on_timeout: fx.Constexpr[bool] = False):
    """Wait until the agent-visible counter at addr reaches target (wrap-safe); on a
    timeout set err_bit and optionally abort the dispatch. Legacy callers go on.
    The clock (s_sendmsg_rtn) is read
    only every 1024 polls: ~1000 spinning CTAs reading it each poll starve a CTA
    that reads it while working (stalls until the spinners time out)."""
    cur = ld_agent(addr)
    t0 = now()
    n = i32(0)
    alive = fx.Boolean(True)
    while before(cur, target) & alive:
        rocdl.s_sleep(SPIN_SLEEP)
        cur = ld_agent(addr)
        n = n + i32(1)
        if (n & i32(1023)) == i32(0):
            alive = (now() - t0) < fx.Int64(DEADLINE)
    if before(cur, target):
        fx.atomic_or(gptr(err_addr), fx.Int32(err_bit), syncscope=AGENT)
        if fx.const_expr(trap_on_timeout):
            device_trap()


@flyc.jit
def spin_sys(addr, target, err_addr, err_bit):
    """spin_agent on a flag a peer writes over xGMI (system scope)."""
    cur = ld_sys(addr)
    t0 = now()
    n = i32(0)
    alive = fx.Boolean(True)
    while before(cur, target) & alive:
        rocdl.s_sleep(SPIN_SLEEP)
        cur = ld_sys(addr)
        n = n + i32(1)
        if (n & i32(1023)) == i32(0):
            alive = (now() - t0) < fx.Int64(DEADLINE)
            # a long wait: drop cached lines (a stale one can hide a peer's update for
            # seconds: rare 20 s timeouts with the data long there)
            acq_sys()
    if before(cur, target):
        fx.atomic_or(gptr(err_addr), fx.Int32(err_bit), syncscope=AGENT)


@flyc.jit
def sync_arrive(sync, bid, ep, n_cta):
    """Thread 0 of a CTA arrives at a grid sync point (config SYNC_*) once in launch
    ep; returns 1 in the grid's last arriver (after an agent-scope acquire of every
    arrival), else 0. The caller releases its CTA's writes first (a global_wb: they
    are in memory before its arrival), so a group's last arriver forwards to the top
    counter without fences of its own."""
    gi = bid // i32(SYNC_GS)
    ng = (n_cta + SYNC_GS - 1) // SYNC_GS
    gs = fx.min(i32(n_cta) - gi * i32(SYNC_GS), i32(SYNC_GS))  # the last group may be short
    last = i32(0)
    old = add_agent(sync + i64(gi) * (LINE * 4), 1)
    if old + i32(1) == gs:
        top = add_agent(sync + SYNC_TOP * 4, 1)
        last = (top + i32(1) == i32(ng)).select(i32(1), i32(0))
    if last == i32(1):
        acq_agent()
    return last


@flyc.jit
def grid_barrier(tid, bid, sync, ep, n_cta, err_addr, err_bit,
                 fail_stop: fx.Constexpr[bool] = False):
    """All CTAs of the grid (co-resident) meet at a sync point: groups' last arrivers
    count at the top counter, every CTA polls it. Agent-scope release / acquire."""
    rel_wg()
    gpu.barrier()
    if tid == i32(0):
        if fx.const_expr(fail_stop or not _EXP_NOFENCE):
            rel_agent(force=fail_stop)
        ng = (n_cta + SYNC_GS - 1) // SYNC_GS
        old = add_agent(sync + i64(bid // i32(SYNC_GS)) * (LINE * 4), 1)
        gs = fx.min(i32(n_cta) - (bid // i32(SYNC_GS)) * i32(SYNC_GS), i32(SYNC_GS))
        if old + i32(1) == gs:
            add_agent(sync + SYNC_TOP * 4, 1)
        spin_agent(sync + SYNC_TOP * 4, i32(ng), err_addr, err_bit,
                   trap_on_timeout=fail_stop)
        acq_agent()
    gpu.barrier()
    acq_wg()


@flyc.jit
def stamp(tid, addr):
    """Debug: thread 0 stores the steady counter (int64) at addr."""
    if tid == i32(0):
        t = now()
        # write-through: a plain store can still sit in an XCD's L2 when the host
        # copies the stamps (rows of an older launch read back)
        st_sys(addr, fx.Int32(t & fx.Int64(0xFFFFFFFF)))
        st_sys(addr + 4, fx.Int32(t >> 32))


# ---- int8 + e8m0 (32-element blocks over 4 lanes x 8 values) ----
def q8_block(vals):
    """A lane's f32s of a 32-element block shared by 32 / len(vals) aligned lanes ->
    (len(vals) / 4 x i32 of int8, the block's e8m0 as i32). Scale: the power of 2
    >= amax / 127."""
    am = abs(fx.Float32(vals[0]))
    for v in vals[1:]:
        am = fx.maxnumf(am, abs(fx.Float32(v)))
    lanes = 32 // len(vals)
    d = 1
    while d < lanes:
        am = fx.maxnumf(am, am.shuffle_xor(i32(d), i32(WAVE_W)))
        d *= 2
    bits = (am * fx.Float32(1.0 / 127.0)).bitcast(fx.Int32)
    e8 = ((bits + i32(0x7FFFFF)) >> i32(23)) & i32(0xFF)
    inv = ((i32(254) - e8) << i32(23)).bitcast(fx.Float32)
    words = []
    for h in range_constexpr(len(vals) // 4):
        w = i32(0)
        for k in range_constexpr(4):
            q = fx.Int32(fmath.roundeven(fx.Float32(vals[4 * h + k]) * inv))
            q = fx.max(fx.min(q, i32(127)), i32(-127))
            w = w | ((q & i32(0xFF)) << i32(8 * k))
        words.append(w)
    return words, e8


def q8_unpack(vw, e8, n):
    """n x i32 of int8 and their e8m0 (i32) -> 4 n f32."""
    sc = ((e8 & i32(0xFF)) << i32(23)).bitcast(fx.Float32)
    out = []
    for h in range_constexpr(n):
        d = fx.Int32(vw[h])
        for k in range_constexpr(4):
            b = (d << i32(24 - 8 * k)) >> i32(24)
            out.append(b.to(fx.Float32) * sc)
    return out


# ---- MXFP4 quantization ----
def bf16x8_f32(v4):
    """A 16 B load (8 bf16 in 4 x i32) -> 8 f32."""
    out = []
    for q in range_constexpr(4):
        w = fx.Int32(v4[q])
        out.append((w << i32(16)).bitcast(fx.Float32))
        out.append((w & i32(-65536)).bitcast(fx.Float32))
    return out


# (experiment copy) MEGA_FDIV: a static scale's divisions (x / scale: every element of a row,
# and of G1's output) without the f32 division, which is ~12 VALU instructions an element
# (v_div_scale x2, v_rcp, 5 FMAs, v_div_fmas, v_div_fixup) and the placement's main cost.
# 2: Markstein's FMA correction, with z = RN(1 / scale) divided once a wave:
#        q = x * z;  twice: r = fma(-scale, q, x); q = fma(r, z, q);  copysign(q, x)
#    5 instructions an element. The first correction leaves q within an ulp of x / scale
#    (x * z alone may be 1.5 away); the second then rounds x / scale itself (its residual
#    is exact: Markstein 1990; Muller et al., Handbook of FP Arithmetic, "division with an
#    FMA"). The copysign keeps -0 / scale = -0. Not the division's bits only where x is
#    not finite or x / scale overflows (NaN instead of inf).
# 1: float(double(x) * (1.0 / double(scale))): the same bits too (the double product is
#    within 2^-51 of x / scale, a quotient of two f32s is never closer than 2^-49 to a
#    midpoint of two f32s), but f64 VALU is slow here: measured 2x slower than the division.
# 3: stock's two formulas (the reference): the input rows x * (1 / scale), as
#    _gather_pad_static_fp8_kernel / downcast_to_static_fp8 (one multiply an element), and
#    G1's output value / scale, as _compute_static_fp8_quant, by 2's sequence.
_STATIC_FDIV = int(__import__("os").environ.get("MEGA_FDIV", "0"))

# (experiment copy) MEGA_FP8SAT=1: MODE.FP16_OVFL set at the kernel's entry, as every Triton
# kernel that casts to FP8 sets it (s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 23, 1), 1).
# With it v_cvt_scalef32_pk8_fp8_f32 saturates a finite value past the FP8 range to +-448
# (0x7e / 0xfe); without it the byte is 0x7f / 0xff (measured: every |x / scale| > 464),
# which stock never produces for a finite quotient.
_STATIC_FP8SAT = __import__("os").environ.get("MEGA_FP8SAT", "0") == "1"
_HWREG_MODE_FP16_OVFL = 1 | (23 << 6)  # hwreg(HW_REG_MODE, 23, 1)


def set_fp8_saturate():
    from flydsl._mlir.dialects import llvm as _llvm

    _llvm.call_intrinsic(None, "llvm.amdgcn.s.setreg",
                         [fx.Int32(_HWREG_MODE_FP16_OVFL).ir_value(), fx.Int32(1).ir_value()], [], [])


def static_recip(scale, rows=False):
    """What static_div takes for a scale: divided once (None: it divides).
    rows: the input rows' quant (not G1's output)."""
    if _STATIC_FDIV == 1:
        return fx.Float64(1.0) / fx.Float32(scale).to(fx.Float64)
    if _STATIC_FDIV == 3 and rows:
        return fx.Float32(1.0) / fx.Float32(scale)
    if _STATIC_FDIV in (2, 3):
        return (fx.Float32(1.0) / fx.Float32(scale), fx.Float32(0.0) - fx.Float32(scale))
    return None


def static_div(value, scale, recip, rows=False):
    if _STATIC_FDIV == 1:
        return (fx.Float32(value).to(fx.Float64) * recip).to(fx.Float32)
    if _STATIC_FDIV == 3 and rows:
        return fx.Float32(value) * recip
    if _STATIC_FDIV in (2, 3):
        x = fx.Float32(value)
        z, neg = recip
        q = x * z
        for _ in range_constexpr(2):
            r = fx.Float32(fx.math.fma(neg, q, x))
            q = fx.Float32(fx.math.fma(r, z, q))
        return fx.Float32(fx.math.copysign(q, x))
    return value / scale


def quant_static_fp8_block32(v4s, scale, recip=None):
    """E4M3FN bits with the original scalar division and no block-scale estimate."""
    words = []
    if recip is None:
        recip = static_recip(scale, rows=True)
    for v in v4s:
        vals = [static_div(value, scale, recip, rows=True) for value in bf16x8_f32(v)]
        packed = fx.Vector(rocdl.cvt_scalef32_pk8_fp8_f32(
            T.vec(2, T.i32),
            fx.Vector.from_elements(vals, fx.Float32).ir_value(),
            fx.Float32(1.0).ir_value(),
        ))
        words += [fx.Int32(packed[0]), fx.Int32(packed[1])]
    return (
        fx.Vector.from_elements(words[:4], fx.Int32),
        fx.Vector.from_elements(words[4:], fx.Int32),
    )


def quant_fp8_block32(v4s):
    """One 32-element MX block, held as four 16 B bf16 loads -> (32 B of MXFP8 (e4m3) as two
    4 x i32, the e8m0 byte as i32). Scale RoundUp, as the MXFP8 activation quant of the
    grouped path (quant_utils.emit_amax_e8m0_native_scale + v_cvt_scalef32_pk8_fp8_f32)."""
    from ..quant_utils import _D

    vals = []
    for v in v4s:
        vals += bf16x8_f32(v)
    level = [abs(fx.Float32(v)) for v in vals]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 3):
            acc = level[i]
            for v in level[i + 1 : i + 3]:
                acc = fx.maxnumf(acc, v)
            nxt.append(acc)
        level = nxt
    amax = fx.minnumf(level[0], fx.Float32(3.4028234663852886e38))
    e8 = fx.Int32(emit_mx_e8m0_scale(amax, dtype=_D.FP8_E4M3))
    scale = (e8 << i32(23)).bitcast(fx.Float32)
    words = []
    for g in range_constexpr(4):
        v8 = fx.Vector.from_elements(vals[8 * g : 8 * g + 8], fx.Float32)
        w2 = fx.Vector(rocdl.cvt_scalef32_pk8_fp8_f32(T.vec(2, T.i32), v8.ir_value(), scale.ir_value()))
        words += [fx.Int32(w2[0]), fx.Int32(w2[1])]
    return (fx.Vector.from_elements(words[:4], fx.Int32),
            fx.Vector.from_elements(words[4:], fx.Int32)), e8


def quant_fp4_block32(v4s):
    """One 32-element MX block, held as four 16 B bf16 loads -> (16 B of packed FP4
    as 4 x i32, the e8m0 byte as i32). Scale RoundUp (torch per_1x32_f4_quant)."""
    vals = []
    for v in v4s:
        vals += bf16x8_f32(v)
    level = [abs(fx.Float32(v)) for v in vals]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 3):
            acc = level[i]
            for v in level[i + 1 : i + 3]:
                acc = fx.maxnumf(acc, v)
            nxt.append(acc)
        level = nxt
    amax = fx.minnumf(level[0], fx.Float32(3.4028234663852886e38))
    e8 = fx.Int32(emit_mx_e8m0_scale(amax))
    scale = (e8 << i32(23)).bitcast(fx.Float32)
    words = []
    for v in v4s:
        bf = fx.Vector(v).bitcast(fx.BFloat16)
        words.append(
            fx.Int32(
                rocdl.cvt_scalef32_pk8_fp4_bf16(
                    T.i32, bf.ir_value(), scale.ir_value()
                )
            )
        )
    return fx.Vector.from_elements(words, fx.Int32), e8
