# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF v1 + Amendment1
"""Exact actual-loader/Quark/frontend direct-combine check with all B12 MoE retained."""
import argparse
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ow_bench.b8_audit import audit_flags
from ow_bench.combine_direct_input_audit import CombineAudit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous evidence")
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
        QuarkW4A8MXFp4MoE,
    )

    assert get_arch() == "gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    reduce_mod = importlib.import_module("aiter.ops.triton.moe.reduce")
    routing_mod, original, quant = front._import_aiter_w4a8()
    stages, combine_records = [], []
    state = dict(
        expected_combine=False,
        launches=0,
        enabled_launches=0,
        fc2_launches=0,
        weight_limit_launches=0,
        observed_features=[],
    )

    class KernelAudit:
        def __getitem__(self, grid):
            kernel = mod_kernel
            launch = kernel[grid]

            def checked(*pos, **kwargs):
                bound = dict(zip(kernel.arg_names, pos)) | kwargs
                features = audit_flags(bound)
                assert bound["waves_per_eu"] == 0
                features.update(
                    {
                        k: bound[k]
                        for k in (
                            "N",
                            "K",
                            "BLOCK_M",
                            "BLOCK_N",
                            "BLOCK_K",
                            "NUM_BUFFERS",
                            "num_warps",
                            "WEIGHT_K_LIMIT",
                        )
                    }
                )
                fc1 = bool(bound["APPLY_SWIGLU"])
                assert bound["WEIGHT_K_LIMIT"] == (0 if fc1 else 1440)
                assert bound["ZERO_PAD_N"] is fc1
                assert bound["N"] == (3072 if fc1 else 2880)
                assert bound["K"] == (2944 if fc1 else 1536)
                assert tuple(
                    bound[k]
                    for k in (
                        "BLOCK_M",
                        "BLOCK_N",
                        "BLOCK_K",
                        "NUM_BUFFERS",
                        "num_warps",
                    )
                ) == ((32, 128, 128, 3, 4) if fc1 else (16, 256, 256, 2, 4))
                assert grid == (bound["grid_m"] * bound["grid_n"],)
                assert bound["grid_n"] == (23 if fc1 else 12)
                if fc1:
                    state["launches"] += 1
                    state["enabled_launches"] += 1
                else:
                    state["fc2_launches"] += 1
                    state["weight_limit_launches"] += 1
                if features not in state["observed_features"]:
                    state["observed_features"].append(features)
                return launch(*pos, **kwargs)

            return checked

    mod_kernel = mod._moe_gemm_a8w4_decode_gluon

    def collect(*pos, **kwargs):
        if kwargs.get("apply_swiglu"):
            assert kwargs.get("zero_padded_N") == 2880
        else:
            assert kwargs.get("zero_padded_K") == 1440
        result = original(*pos, **kwargs)
        stages.append(result)
        return result

    def exact(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert bool(torch.isfinite(actual.float()).all())
        assert bool(torch.isfinite(expected.float()).all())
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    def weights(seed):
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
                torch.randn(shape, dtype=torch.float32, device="cuda", generator=gen)
                * 0.01
            )

        prepared = front.prepare_w4a8_gfx1250_flydsl_weights(
            fp4(128, 2880, 1440),
            scale(128, 2880, 90),
            bias(128, 2880),
            fp4(128, 2880, 720),
            scale(128, 2880, 45),
            bias(128, 2880),
        )
        assert prepared.intermediate_size == 1440
        kwargs = QuarkW4A8MXFp4MoE._gfx1250_gemm_weights(
            SimpleNamespace(flydsl_weights=prepared), None
        )
        assert kwargs["intermediate_size"] == 1440
        assert kwargs["w13_weight"].data_ptr() == prepared.gluon_w13.data_ptr()
        return prepared, kwargs

    def logits(pattern, gen):
        result = torch.randn(
            (168, 128), dtype=torch.float32, device="cuda", generator=gen
        )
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

    records = []
    with patch.object(mod, "_32K_MOE_UP_ROW_TILES", True), patch.object(
        mod, "_moe_gemm_a8w4_decode_gluon", KernelAudit()
    ), patch.object(mod, "_GPT_OSS_SPARSE_FC1_WMMA", True), patch.object(
        mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True
    ), patch.object(
        front, "_ZERO_PAD_FC1", True
    ), patch.object(
        front, "_ZERO_PAD_FC2_K", True
    ), patch.object(
        front, "_import_aiter_w4a8", lambda: (routing_mod, collect, quant)
    ), patch.object(
        reduce_mod, "_GPT_OSS_COMBINE_DIRECT_INPUT", False
    ), patch.object(
        reduce_mod,
        "_reduce_grouped_gluon",
        CombineAudit(
            reduce_mod._reduce_grouped_gluon,
            lambda: state["expected_combine"],
            combine_records,
        ),
    ):
        for seed in (51, 52):
            prepared, gemm_kwargs = weights(seed)
            gen = torch.Generator(device="cuda").manual_seed(13000 + seed)
            a13 = torch.tensor(0.03125, dtype=torch.float32, device="cuda")
            a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
            for fused in (False, True):
                with patch.object(front, "_FUSED_GATHER_QUANT", fused), patch.object(
                    front, "_KERNEL_GATHER", False
                ):
                    for pattern in (
                        "random",
                        "uniform",
                        "tied",
                        "skewed",
                        "concentrated",
                    ):
                        hidden = (
                            torch.randn(
                                (168, 2880),
                                dtype=torch.float32,
                                device="cuda",
                                generator=gen,
                            )
                            * 0.1
                        ).bfloat16()
                        router = logits(pattern, gen)

                        def forward(enabled):
                            state["expected_combine"] = bool(enabled)
                            reduce_mod._GPT_OSS_COMBINE_DIRECT_INPUT = bool(enabled)
                            stages.clear()
                            output = front.aiter_w4a8_gfx1250_forward(
                                hidden_states=hidden,
                                router_logits=router,
                                topk=4,
                                a13_scale=a13,
                                a2_scale=a2,
                                gemm1_alpha=1.702,
                                gemm1_limit=7.0,
                                **gemm_kwargs
                            )
                            assert len(stages) == 2
                            return (stages[0], output)

                        expected = forward(False)
                        actual = forward(True)
                        for a, b in zip(actual, expected):
                            exact(a, b)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            replay = forward(True)
                        for change in (False, True):
                            if change:
                                hidden.mul_(0.5)
                                router.copy_(
                                    logits(
                                        "skewed" if pattern == "random" else "random",
                                        gen,
                                    )
                                )
                            expected = forward(False)
                            for tensor in replay:
                                tensor.view(torch.uint8).fill_(127)
                            graph.replay()
                            torch.cuda.synchronize()
                            for a, b in zip(replay, expected):
                                exact(a, b)
                        graph.reset()
                        records.append(
                            dict(
                                seed=seed,
                                fused_gather=fused,
                                pattern=pattern,
                                status="pass",
                                eager_exact=True,
                                poisoned_graph_exact=True,
                                changed_source_and_routing_exact=True,
                            )
                        )
            del prepared
    assert len(records) == 20
    assert (
        state["launches"]
        == state["enabled_launches"]
        == state["fc2_launches"]
        == state["weight_limit_launches"]
        == 100
    )
    assert len(combine_records) == 100
    assert sum(r["DIRECT_X_BUFFER"] for r in combine_records) == 40
    state.update(
        combine_launches=100,
        direct_combine_launches=40,
        observed_combine=[
            dict(t) for t in sorted({tuple(r.items()) for r in combine_records})
        ],
    )
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        cases=records,
        launch_audit=state,
        combine_direct_input=True,
        combine_direct_chunks=True,
        source="actual SGLang loader + Quark metadata + full frontend; both gather paths; unchanged and changed poisoned graphs",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
