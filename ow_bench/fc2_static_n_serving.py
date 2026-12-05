# SPDX-License-Identifier: Apache-2.0
# opt_weekend BRIEF.md v1 + Amendment 1
"""Exact SGLang loader/Quark/frontend gates for fixed-N FC2 N specialization."""

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ow_bench.fc2_static_n_audit import LaunchAudit, effective_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior evidence; use a new output path")
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
        QuarkW4A8MXFp4MoE,
    )

    assert get_arch() == "gfx1250", "Actual GPU gates require gfx1250"
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_mod, original, quant = front._import_aiter_w4a8()
    kernel = mod._moe_gemm_a8w4_decode_gluon
    stages = []
    rd = SimpleNamespace(block_m=16)
    configs = {
        projection: effective_config(
            mod.get_kernel_config_gluon(672, n, k, rd), paired=projection == "fc1"
        )
        for projection, n, k in (("fc1", 3072, 2944), ("fc2", 2880, 1536))
    }
    audit = LaunchAudit(kernel, expected_configs=configs)

    def collect(*pos, **kwargs):
        assert "zero_padded_N" not in kwargs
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
        kwargs = QuarkW4A8MXFp4MoE._gfx1250_gemm_weights(
            SimpleNamespace(flydsl_weights=prepared), None
        )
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
    for static_n in (1,):
        with patch.object(mod, "_32K_MOE_UP_ROW_TILES", True), patch.object(
            mod, "_GPT_OSS_SPARSE_FC1_WMMA", True
        ), patch.object(mod, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True), patch.object(
            mod, "_GPT_OSS_FC2_STATIC_N", False
        ), patch.object(
            mod, "_moe_gemm_a8w4_decode_gluon", audit
        ), patch.object(
            front, "_import_aiter_w4a8", lambda: (routing_mod, collect, quant)
        ):
            for seed in (51, 52):
                prepared, gemm_kwargs = weights(seed)
                gen = torch.Generator(device="cuda").manual_seed(13000 + seed)
                a13 = torch.tensor(0.03125, dtype=torch.float32, device="cuda")
                a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
                for fused in (False, True):
                    with patch.object(
                        front, "_FUSED_GATHER_QUANT", fused
                    ), patch.object(front, "_KERNEL_GATHER", False):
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

                            def forward(mode):
                                mod._GPT_OSS_FC2_STATIC_N = mode
                                audit.mode = mode
                                stages.clear()
                                output = front.aiter_w4a8_gfx1250_forward(
                                    hidden_states=hidden,
                                    router_logits=router,
                                    topk=4,
                                    a13_scale=a13,
                                    a2_scale=a2,
                                    gemm1_alpha=1.702,
                                    gemm1_limit=7.0,
                                    **gemm_kwargs,
                                )
                                assert len(stages) == 2
                                return stages[0], output

                            expected = forward(0)
                            actual = forward(static_n)
                            for a, b in zip(actual, expected):
                                exact(a, b)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                replay = forward(static_n)
                            for change in (False, True):
                                if change:
                                    hidden.mul_(0.5)
                                    router.copy_(
                                        logits(
                                            (
                                                "skewed"
                                                if pattern == "random"
                                                else "random"
                                            ),
                                            gen,
                                        )
                                    )
                                expected = forward(0)
                                for tensor in replay:
                                    tensor.view(torch.uint8).fill_(0x7F)
                                graph.replay()
                                torch.cuda.synchronize()
                                for a, b in zip(replay, expected):
                                    exact(a, b)
                            graph.reset()
                            records.append(
                                dict(
                                    seed=seed,
                                    static_n=static_n,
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
    assert audit.enabled_launches["fc1"] == 0 and audit.enabled_launches["fc2"] > 0
    result = dict(
        brief="v1 + Amendment 1",
        status="pass",
        cases=records,
        launch_audit=audit.summary(),
        source="actual SGLang B7 loader + Quark handoff + full frontend; both gather paths; FP8 FC1 and final BF16; fixed FC2 N descriptors and output masks; B7 sparse FC1 unchanged",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
