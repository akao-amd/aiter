# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Real B13 frontend, retained launch checks and 16-stage exact gates."""

from contextlib import ExitStack, contextmanager
from functools import partial
import importlib
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ow_bench.fc2_group_order_retained_audit import audit_flags
from ow_bench.sparse_fc1_buffers_config import select_config


STAGES = (
    "topk_values",
    "topk_indices",
    "bitmap",
    "bitmap_scratch",
    "bitmap_partials",
    "gate_scales",
    "expert_histogram",
    "raw_offsets",
    "padded_offsets",
    "block_map",
    "gather_indices",
    "scatter_indices",
    "gathered_fp8",
    "fc1_fp8",
    "raw_fc2_bf16",
    "final_bf16",
)


def exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert bool(torch.isfinite(actual.float()).all())
    assert bool(torch.isfinite(expected.float()).all())
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def compare(actual, expected):
    assert len(actual) == len(expected) == len(STAGES)
    for name, a, b in zip(STAGES, actual, expected, strict=True):
        try:
            exact(a, b)
        except AssertionError as error:
            raise AssertionError(name) from error


def poison(outputs):
    for tensor in outputs:
        temporary = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        temporary.view(torch.uint8).fill_(0xA5)
        tensor.copy_(temporary)


def weights(seed):
    # Same raw served-shape banks as REQ60's fc1_source_fp8_gather_inputs.
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
        QuarkW4A8MXFp4MoE,
    )

    gen = torch.Generator(device="cuda").manual_seed(seed)

    def fp4(*shape):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen
        )

    def scale(*shape):
        return torch.randint(
            120, 125, shape, dtype=torch.uint8, device="cuda", generator=gen
        )

    def bias(*shape):
        return (
            torch.randn(shape, dtype=torch.float32, device="cuda", generator=gen) * 0.01
        )

    prepared = front.prepare_w4a8_gfx1250_flydsl_weights(
        fp4(128, 2880, 1440),
        scale(128, 2880, 90),
        bias(128, 2880),
        fp4(128, 2880, 720),
        scale(128, 2880, 45),
        bias(128, 2880),
    )
    kwargs = QuarkW4A8MXFp4MoE._gfx1250_gemm_weights(
        SimpleNamespace(flydsl_weights=prepared), None
    )
    assert prepared.intermediate_size == kwargs["intermediate_size"] == 1440
    assert kwargs["w13_weight"].data_ptr() == prepared.gluon_w13.data_ptr()
    return prepared, kwargs


def logits(pattern, gen):
    result = torch.randn((168, 128), dtype=torch.float32, device="cuda", generator=gen)
    if pattern == "tied":
        result.zero_()
    elif pattern == "uniform":
        ids = torch.arange(672, device="cuda").view(168, 4).remainder(128).long()
        result.fill_(-100)
        result.scatter_(1, ids, 1)
    elif pattern == "skewed":
        result[:, :16] += 4
    elif pattern == "concentrated":
        result[:, :4] += 100
    else:
        assert pattern == "random"
    return result


@contextmanager
def b13_config(front, moe, route):
    with ExitStack() as stack:
        for obj, name, value in (
            (moe, "_FC1_WEIGHT_N_BOUND", True),
            (moe, "_GPT_OSS_FC1_EPILOGUE_ROW8", True),
            (moe, "_32K_MOE_UP_ROW_TILES", True),
            (moe, "_GPT_OSS_SPARSE_FC1_WMMA", True),
            (moe, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True),
            (moe, "_MOE_GENERAL_FC1", True),
            (moe, "_MOE_GENERAL_FC2", True),
            (front, "_ZERO_PAD_FC1", True),
            (front, "_ZERO_PAD_FC2_K", True),
            (front, "_ZERO_PAD_GENERAL", True),
            (front, "_FUSED_GATHER_QUANT", True),
            (front, "_KERNEL_GATHER", False),
            (route, "is_tdm_avail", lambda: False),
            (route, "_GPT_OSS_FUSED_ROUTING", True),
            (route, "_USE_HERD", False),
        ):
            stack.enter_context(patch.object(obj, name, value))
        yield


@contextmanager
def buffer_config(moe, buffers):
    original = moe.get_kernel_config_gluon
    with patch.object(
        moe, "get_kernel_config_gluon", partial(select_config, original, buffers)
    ):
        yield


class LaunchAudit:
    def __init__(self, kernel, buffers, *, group_order=False):
        self.kernel, self.buffers = kernel, buffers
        assert type(group_order) is bool
        self.group_order = group_order
        self.weight_n_bound = self.row8 = True
        self.records, self.raw_fc2, self.fc1_inputs = [], [], []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kw):
            bound = dict(zip(self.kernel.arg_names, pos)) | kw
            retained = audit_flags(bound, fc1_buffers=self.buffers)
            assert bound["num_tokens"] == 672 and bound["GatherIndx"] is None
            assert bound["N_EXPTS_ACT"] == 4
            assert bound["PRESHUFFLED"] and bound["SWIZZLE_MX_SCALE"] == "GFX1250_SCALE"
            assert grid == (bound["grid_m"] * bound["grid_n"],)
            assert not bound["EP_SCATTER"] and not bound["HAS_MX_OUT"]
            fc1 = bool(bound["APPLY_SWIGLU"])
            n_limit = bound.get("WEIGHT_N_LIMIT", 0)
            assert type(n_limit) is int
            assert n_limit == (2880 if self.weight_n_bound and fc1 else 0)
            row8 = bound.get("FC1_EPILOGUE_ROW8", False)
            assert type(row8) is bool
            assert row8 == (self.row8 and fc1)
            row_group = bound.get("FC2_ROW_GROUP", 1)
            static_grid = bound.get("FC2_STATIC_GRID", (0, 0))
            grouped = self.group_order and not fc1
            assert type(row_group) is int and row_group == (2 if grouped else 1)
            assert type(static_grid) is tuple and static_grid == (
                (162, 12) if grouped else (0, 0)
            )
            assert bound["grid_m"] == 162
            assert bound["ExptOffsSum"] is not None and bound["ExptData"] is not None
            if fc1:
                assert bound["X"].shape == (672, 2944)
                assert bound["X"].dtype == torch.float8_e4m3fn
                assert bound["ZERO_PAD_N"] and bound["ROW_TILE_FACTOR"] == 2
                assert (
                    bound["WEIGHT_K_LIMIT"] == 0
                    and bound["Y"].dtype == torch.float8_e4m3fn
                )
                assert bound["B"].dtype == torch.float32 and bound["Gammas"] is None
                self.fc1_inputs.append(bound["X"])
            else:
                assert tuple(
                    bound[k]
                    for k in (
                        "N",
                        "K",
                        "BLOCK_M",
                        "BLOCK_N",
                        "BLOCK_K",
                        "NUM_BUFFERS",
                        "num_warps",
                    )
                ) == (2880, 1536, 16, 256, 256, 2, 4)
                assert bound["ROW_TILE_FACTOR"] == 1
                assert bound["WEIGHT_K_LIMIT"] == 1440
                assert bound["B"].dtype == torch.float32
                assert bound["grid_n"] == 12 and bound["Y"].dtype == torch.bfloat16
                self.raw_fc2.append(bound["Y"])
            self.records.append(
                dict(
                    role="fc1" if fc1 else "fc2",
                    buffers=bound["NUM_BUFFERS"],
                    weight_k_limit=bound["WEIGHT_K_LIMIT"],
                    num_tokens=bound["num_tokens"],
                    n=bound["N"],
                    k=bound["K"],
                    block_m=bound["BLOCK_M"],
                    block_n=bound["BLOCK_N"],
                    block_k=bound["BLOCK_K"],
                    warps=bound["num_warps"],
                    grid_m=bound["grid_m"],
                    weight_n_limit=n_limit,
                    row8=row8,
                    group_order=grouped,
                    row_group=row_group,
                    static_grid=list(static_grid),
                    gamma_dtype=(
                        str(bound["Gammas"].dtype)
                        if bound["Gammas"] is not None
                        else None
                    ),
                    **retained,
                )
            )
            return launch(*pos, **kw)

        return checked

    def summary(self):
        fc1 = [r for r in self.records if r["role"] == "fc1"]
        fc2 = [r for r in self.records if r["role"] == "fc2"]
        assert len(fc1) == len(fc2) and fc1
        return dict(
            fc1_launches=len(fc1),
            fc2_launches=len(fc2),
            zero_weight_k_1440_launches=sum(r["weight_k_limit"] == 1440 for r in fc2),
            selected_fc1_buffers=self.buffers,
            selected_fc1_weight_n_bound=self.weight_n_bound,
            selected_fc1_row8=self.row8,
            row8_fc1_launches=sum(r["row8"] for r in fc1),
            weight_n_2880_launches=sum(r["weight_n_limit"] == 2880 for r in fc1),
            retained_sparse_zero_fc1=True,
            selected_fc2_group_order=self.group_order,
            grouped_fc2_launches=sum(r["group_order"] for r in fc2),
            records=self.records,
        )


def call_stages(front, moe, route, hidden, router, a13, a2, kwargs, buffers):
    top = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    original_top, original_route = top.topk, route.routing
    original_preprocess = front._gather_pad_static_fp8
    _, original_gemm, quant = front._import_aiter_w4a8()
    audit = LaunchAudit(moe._moe_gemm_a8w4_decode_gluon, buffers)
    top_stages, route_stages, gemm_stages, preprocess = [], [], [], []

    def collect_top(*pos, **kw):
        values, ids, bitmap = result = original_top(*pos, **kw)
        top_stages.extend(
            (values, ids, bitmap.data, bitmap.scratchpad, bitmap.scratchpad_partials)
        )
        return result

    def collect_route(*pos, **kw):
        rd, gather, scatter = result = original_route(*pos, **kw)
        route_stages.extend(
            (
                rd.gate_scal,
                rd.expt_hist,
                rd.expt_data.token_offs_raw,
                rd.expt_data.token_offs_pad,
                rd.expt_data.block_pid_map,
                gather,
                scatter,
            )
        )
        return result

    def collect_gemm(*pos, **kw):
        if kw.get("apply_swiglu"):
            assert kw["zero_padded_N"] == 2880
        else:
            assert kw["zero_padded_K"] == 1440
        result = original_gemm(*pos, **kw)
        gemm_stages.append(result)
        return result

    def collect_preprocess(*pos, **kw):
        assert not kw.get("prequantized", False) and pos[0] is hidden
        result = original_preprocess(*pos, **kw)
        preprocess.append(result)
        return result

    with buffer_config(moe, buffers), ExitStack() as stack:
        for obj, name, value in (
            (moe, "_moe_gemm_a8w4_decode_gluon", audit),
            (front, "_import_aiter_w4a8", lambda: (route, collect_gemm, quant)),
            (top, "topk", collect_top),
            (route, "routing", collect_route),
            (front, "_gather_pad_static_fp8", collect_preprocess),
        ):
            stack.enter_context(patch.object(obj, name, value))
        output = front.aiter_w4a8_gfx1250_forward(
            hidden,
            router,
            4,
            a13_scale=a13,
            a2_scale=a2,
            gemm1_alpha=1.702,
            gemm1_limit=7.0,
            **kwargs,
        )
    assert len(top_stages) == 5 and len(route_stages) == 7 and len(gemm_stages) == 2
    assert len(audit.raw_fc2) == len(audit.fc1_inputs) == 1
    assert len(preprocess) == int(front._FUSED_GATHER_QUANT)
    if preprocess:
        assert preprocess[0] is audit.fc1_inputs[0]
    return (
        *top_stages,
        *route_stages,
        audit.fc1_inputs[0],
        gemm_stages[0],
        audit.raw_fc2[0],
        output,
    ), audit.summary()
