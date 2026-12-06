# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""B12 loader/frontend gates for the public combined FC2 weight/scale path."""

import argparse
from contextlib import ExitStack, contextmanager
import importlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ow_bench.b8_audit import audit_flags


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
def b12_config(front, moe, route):
    with ExitStack() as stack:
        for obj, name, value in (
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


class LaunchAudit:
    def __init__(self, kernel, enabled, payload):
        self.kernel, self.enabled, self.payload = kernel, enabled, payload
        self.records, self.raw_fc2, self.fc1_inputs = [], [], []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kw):
            bound = dict(zip(self.kernel.arg_names, pos)) | kw
            retained = audit_flags(bound)
            assert bound["num_tokens"] == 672 and bound["GatherIndx"] is None
            assert bound["N_EXPTS_ACT"] == 4
            fc1 = bound["APPLY_SWIGLU"]
            if fc1:
                assert bound["X"].shape == (672, 2944)
                assert bound["X"].dtype == torch.float8_e4m3fn
                assert (
                    bound["COMBINED_WEIGHT_SCALES"] is False
                    and bound["PackedW"] is None
                )
                assert bound["ZERO_PAD_N"] and bound["ROW_TILE_FACTOR"] == 2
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
                assert bound["WEIGHT_K_LIMIT"] == 1440
                assert bound["B"].dtype == torch.float32
                assert bound["COMBINED_WEIGHT_SCALES"] is self.enabled
                assert bound["PackedW"] is (self.payload if self.enabled else None)
                assert bound["grid_n"] == 12 and grid == (bound["grid_m"] * 12,)
                assert bound["Y"].dtype == torch.bfloat16
                self.raw_fc2.append(bound["Y"])
            self.records.append(
                dict(
                    role="fc1" if fc1 else "fc2",
                    combined_weight_scales=bool(bound["COMBINED_WEIGHT_SCALES"]),
                    weight_k_limit=bound["WEIGHT_K_LIMIT"],
                    num_tokens=bound["num_tokens"],
                    packed_pointer_exact=True,
                    **retained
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
            combined_fc2_launches=sum(r["combined_weight_scales"] for r in fc2),
            zero_weight_k_1440_launches=sum(r["weight_k_limit"] == 1440 for r in fc2),
            packed_pointer_exact=all(r["packed_pointer_exact"] for r in self.records),
            retained_sparse_zero_fc1=True,
            records=self.records,
        )


def call_stages(front, moe, route, hidden, router, a13, a2, kwargs, payload, enabled):
    top = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    original_top, original_route = top.topk, route.routing
    original_preprocess = front._gather_pad_static_fp8
    _, original_gemm, quant = front._import_aiter_w4a8()
    audit = LaunchAudit(moe._moe_gemm_a8w4_decode_gluon, enabled, payload)
    top_stages, route_stages, gemm_stages, preprocess = [], [], [], []

    def collect_top(*pos, **kw):
        result = original_top(*pos, **kw)
        values, ids, bitmap = result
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
            assert "combined_weight_scales" not in kw
        else:
            assert kw["zero_padded_K"] == 1440
            kw["combined_weight_scales"] = payload
        result = original_gemm(*pos, **kw)
        gemm_stages.append(result)
        return result

    def collect_preprocess(*pos, **kw):
        assert not kw.get("prequantized", False) and pos[0] is hidden
        result = original_preprocess(*pos, **kw)
        preprocess.append(result)
        return result

    with ExitStack() as stack:
        for obj, name, value in (
            (moe, "_GPT_OSS_FC2_COMBINED_WEIGHT_SCALES", enabled),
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
            **kwargs
        )
    assert len(top_stages) == 5 and len(route_stages) == 7
    assert (
        len(gemm_stages) == 2
        and len(audit.raw_fc2) == len(audit.fc1_inputs) == len(preprocess) == 1
    )
    assert preprocess[0] is audit.fc1_inputs[0]
    return (
        *top_stages,
        *route_stages,
        preprocess[0],
        gemm_stages[0],
        audit.raw_fc2[0],
        output,
    ), audit.summary()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), "Preserve prior evidence"
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe

    assert get_arch() == "gfx1250"
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    records, witnesses = [], []
    with b12_config(front, moe, route):
        for seed in (51, 52):
            prepared, kwargs = weights(seed)
            replacement, changed_kwargs = weights(seed + 100)
            original = {
                k: v.clone() for k, v in kwargs.items() if isinstance(v, torch.Tensor)
            }
            initial_payload = moe.pack_moe_fc2_weight_scales(
                kwargs["w2_weight"], kwargs["w2_weight_scale"]
            )
            changed_payload = moe.pack_moe_fc2_weight_scales(
                changed_kwargs["w2_weight"], changed_kwargs["w2_weight_scale"]
            )
            payload = initial_payload.clone()
            gen = torch.Generator(device="cuda").manual_seed(13061 + seed)
            for dtype, stride, pattern in itertools.product(
                (torch.float32, torch.bfloat16),
                (128, 256),
                ("random", "uniform", "tied", "skewed", "concentrated"),
            ):
                for key, value in original.items():
                    kwargs[key].copy_(value)
                payload.copy_(initial_payload)
                hidden = (
                    torch.randn(
                        (168, 2880), dtype=torch.float32, device="cuda", generator=gen
                    )
                    * 0.1
                ).bfloat16()
                hidden[0, 0] = -0.0
                router = torch.empty_strided(
                    (168, 128), (stride, 1), dtype=dtype, device="cuda"
                )
                router.copy_(logits(pattern, gen).to(dtype))
                a13 = torch.tensor(0.0073, dtype=torch.float32, device="cuda")
                a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")

                def call(enabled):
                    outputs, audit = call_stages(
                        front,
                        moe,
                        route,
                        hidden,
                        router,
                        a13,
                        a2,
                        kwargs,
                        payload,
                        enabled,
                    )
                    witnesses.append(
                        dict(
                            seed=seed,
                            pattern=pattern,
                            logits_dtype=str(dtype),
                            rowstride=stride,
                            enabled=enabled,
                            **audit
                        )
                    )
                    return outputs

                compare(call(True), call(False))
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replay = call(True)
                try:
                    for changed in (False, True):
                        if changed:
                            hidden.mul_(0.5)
                            router.copy_(
                                logits(
                                    "skewed" if pattern == "random" else "random", gen
                                ).to(dtype)
                            )
                            a13.fill_(0.0137)
                            a2.fill_(0.3)
                            for key, value in changed_kwargs.items():
                                if isinstance(value, torch.Tensor):
                                    kwargs[key].copy_(value)
                            payload.copy_(changed_payload)
                        expected = call(False)
                        poison(replay)
                        for _ in range(3):
                            graph.replay()
                        torch.cuda.synchronize()
                        compare(replay, expected)
                finally:
                    graph.reset()
                records.append(
                    dict(
                        seed=seed,
                        logits_dtype=str(dtype),
                        rowstride=stride,
                        pattern=pattern,
                        status="pass",
                        exact_stages=16,
                        live_input_router_weight_scale_bias_packed_poisoned_graph_exact=True,
                    )
                )
            del prepared, replacement, original
    assert len(records) == 40 and len(witnesses) == 200
    assert sum(w["enabled"] for w in witnesses) == 80
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=records,
        stages=list(STAGES),
        witnesses=witnesses,
        reference="Actual B12 loader/Quark/frontend, fused FP8 gather, sparse and zero-tail FC1, zero-weight-K FC2",
        scope="Packed payload injected through public GEMM wrapper; no automatic model-loader integration",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(dict(status="pass", cases=len(records), witnesses=len(witnesses))),
        flush=True,
    )


if __name__ == "__main__":
    main()
