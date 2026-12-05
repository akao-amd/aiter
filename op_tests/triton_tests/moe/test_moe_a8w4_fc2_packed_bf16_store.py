# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Check the measured FC2 packed BF16 stores against B11zk with sparse/zero-tail FC1 retained."""

import importlib
from functools import partial
from unittest.mock import patch

from ow_bench.b8_audit import audit_flags

import pytest
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a8w4 import _pack_bf16x2
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
    assert_exact,
    disable_tdm_gather,
    down,
    make_inputs,
    make_weights,
    up,
)
from op_tests.triton_tests.moe.test_moe_a8w4_zero_padding import (
    boundary_inputs,
    copy_routing_case,
)


@pytest.fixture(scope="module", params=[51, 52])
def weights(request):
    return make_weights(request.param)


@pytest.fixture
def wrapper(monkeypatch):
    if get_arch() != "gfx1250":
        pytest.skip("FC2 packed BF16 store measurement requires gfx1250")
    disable_tdm_gather(monkeypatch)
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    monkeypatch.setattr(mod, "_32K_MOE_UP_ROW_TILES", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True)
    monkeypatch.setattr(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True)
    kernel = mod._moe_gemm_a8w4_decode_gluon
    state = dict(fc1=0, fc2=0, candidate=0)

    class KernelAudit:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def checked(*pos, **kwargs):
                bound = dict(zip(kernel.arg_names, pos)) | kwargs
                audit_flags(bound)
                if bound["APPLY_SWIGLU"]:
                    assert bound["ZERO_PAD_N"] == (bound["num_tokens"] == 672)
                    assert not bound["PACKED_BF16_STORE"]
                    assert bound["WEIGHT_K_LIMIT"] == 0
                    state["fc1"] += 1
                else:
                    enabled = (
                        mod._GPT_OSS_FC2_PACKED_BF16_STORE
                        and bound["num_tokens"] == 672
                    )
                    assert bound["N"] == 2880 and bound["K"] == 1536
                    assert bound["PACKED_BF16_STORE"] == enabled
                    assert bound["WEIGHT_K_LIMIT"] == (
                        1440 if bound["num_tokens"] == 672 else 0
                    )
                    assert bound["ROW_TILE_FACTOR"] == 1
                    assert tuple(
                        bound[key]
                        for key in (
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "NUM_BUFFERS",
                            "num_warps",
                        )
                    ) == (16, 256, 256, 2, 4)
                    assert bound["grid_n"] == 12
                    assert grid == (bound["grid_m"] * 12,)
                    state["fc2"] += 1
                    state["candidate"] += int(enabled)
                return launch(*pos, **kwargs)

            return checked

    monkeypatch.setattr(mod, "_moe_gemm_a8w4_decode_gluon", KernelAudit())
    yield mod, state
    assert state["fc1"] and state["fc2"]


def stages(mod, case, weights, enabled):
    with patch.object(mod, "_GPT_OSS_FC2_PACKED_BF16_STORE", enabled):
        intermediate = up(partial(mod.moe_gemm_a8w4, zero_padded_N=2880), case, weights)
        raw = down(
            partial(mod.moe_gemm_a8w4, zero_padded_K=1440),
            intermediate,
            case,
            weights,
            False,
        )
        final = down(
            partial(mod.moe_gemm_a8w4, zero_padded_K=1440),
            intermediate,
            case,
            weights,
            True,
        )
        return intermediate, raw, final


@pytest.mark.parametrize(
    "batch,pattern,count,bias_enabled,gamma_enabled",
    [
        (batch, pattern, None, True, True)
        for batch in (8, 44, 168)
        for pattern in ("random", "uniform", "tied", "skewed", "concentrated")
    ]
    + [
        (168, "boundary", count, True, True)
        for count in (1, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 168)
    ]
    + [
        (168, "boundary", count, bias_enabled, gamma_enabled)
        for count in (15, 17)
        for bias_enabled, gamma_enabled in (
            (False, True),
            (True, False),
            (False, False),
        )
    ],
)
def test_fc2_packed_bf16_store_stages_exact(
    wrapper, weights, batch, pattern, count, bias_enabled, gamma_enabled
):
    mod, state = wrapper
    case = boundary_inputs(count) if count is not None else make_inputs(batch, pattern)
    if not bias_enabled:
        weights = [(w, scale, None, layout) for w, scale, _, layout in weights]
    if not gamma_enabled:
        case[2].gate_scal = None
    expected = stages(mod, case, weights, False)
    actual = stages(mod, case, weights, True)
    for candidate, reference in zip(actual, expected):
        assert_exact(candidate, reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, case, weights, True)
    for changed in (False, True):
        if changed:
            case[0].copy_(case[0].float().mul(0.5).to(case[0].dtype))
        expected = stages(mod, case, weights, False)
        for output in replay:
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for candidate, reference in zip(replay, expected):
            assert_exact(candidate, reference)
        if batch == 168:
            assert (
                torch.count_nonzero(replay[0][:, 1472:].view(torch.uint8)).item() == 0
            )
    assert bool(state["candidate"]) == (batch == 168)
    graph.reset()


@pytest.mark.parametrize("low,high", [(16, 17), (32, 33)])
def test_fc2_packed_bf16_store_histogram_transition(wrapper, weights, low, high):
    mod, state = wrapper
    states = {count: boundary_inputs(count) for count in (low, high)}
    case = boundary_inputs(low)
    stages(mod, case, weights, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = stages(mod, case, weights, True)
    for count in (low, high, low, high, low):
        copy_routing_case(case, states[count])
        expected = stages(mod, case, weights, False)
        for output in replay:
            output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for candidate, reference in zip(replay, expected):
            assert_exact(candidate, reference)
        assert torch.count_nonzero(replay[0][:, 1472:].view(torch.uint8)).item() == 0
    assert state["candidate"]
    graph.reset()


@gluon.jit
def _encoding_store(Y, X, M, N, BLOCK_N: gl.constexpr):
    # Use the real FC2 accumulator distribution. Reference encodings are
    # the input bytes, independent of floating point arithmetic or packing.
    layout: gl.constexpr = gl.amd.AMDWMMALayout(
        3,
        transposed=True,
        warp_bases=[[0, 1], [0, 2]],
        reg_bases=[],
        instr_shape=[16, 16, 128],
    )
    row = gl.program_id(0) * 16
    col = gl.program_id(1) * BLOCK_N
    rm = gl.arange(0, 16, layout=gl.SliceLayout(1, layout))
    rn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, layout))
    offsets = (row + rm[:, None]) * N + col + rn[None, :]
    valid = (row + rm[:, None] < M) & (col + rn[None, :] < N)
    out = gl.amd.gfx1250.buffer_load(X, offsets, mask=valid, other=0)
    packed = _pack_bf16x2(out)
    packed_layout: gl.constexpr = packed.type.layout
    pm = gl.arange(0, 16, layout=gl.SliceLayout(1, packed_layout))
    pn = gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, packed_layout))
    offsets = (row + pm[:, None]) * (N // 2) + col // 2 + pn[None, :]
    valid = (row + pm[:, None] < M) & (col // 2 + pn[None, :] < N // 2)
    gl.amd.gfx1250.buffer_store(
        packed, Y.to(gl.pointer_type(gl.uint32)), offsets, mask=valid
    )


@pytest.mark.parametrize("rows", [1, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 168])
@pytest.mark.parametrize("columns", [64, 2880])
def test_fc2_packed_bf16_raw_encodings_and_tail(rows, columns):
    if get_arch() != "gfx1250":
        pytest.skip("Actual BF16 encoding store gate requires gfx1250")
    bits = torch.arange(rows * columns, device="cuda").remainder(65536).to(torch.int16)
    source = bits.view(torch.bfloat16).view(rows, columns)
    storage = torch.full(
        (rows * columns + 64,), 0x1234, dtype=torch.int16, device="cuda"
    )
    output = storage[32:-32].view(torch.bfloat16).view(rows, columns)
    grid = (triton.cdiv(rows, 16), triton.cdiv(columns, 256))

    def launch():
        _encoding_store[grid](output, source, rows, columns, 256, num_warps=4)

    def check():
        # Includes signed zeros, subnormals, infinities and all NaN payloads.
        assert torch.equal(output.view(torch.uint8), source.view(torch.uint8))
        assert bool((storage[:32] == 0x1234).all())
        assert bool((storage[-32:] == 0x1234).all())

    launch()
    torch.cuda.synchronize()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for change in (False, True):
        if change:
            source.view(torch.uint8).bitwise_xor_(0x80)
        output.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        check()
    graph.reset()
