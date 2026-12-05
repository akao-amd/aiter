# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Recovered full-frontend gross-J measurements for top-k/source FP8 quantization."""

import argparse
from contextlib import contextmanager
import importlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import time
from unittest.mock import patch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power-output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", type=int, default=[0, 1])
    parser.add_argument(
        "--patterns", nargs="+", default=["random", "skewed", "concentrated"]
    )
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--reference-fused-gather",
        type=int,
        choices=(1,),
        default=1,
        help="B12 serving reference uses fused gather/quant in both arms",
    )
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    assert args.modes == [0, 1] and args.patterns == [
        "random",
        "skewed",
        "concentrated",
    ]
    assert args.pool == 4 and args.calls == 32
    assert args.seconds == 8 and args.rounds == 2
    return args


def main():
    args = parse_args()
    if args.describe:
        print(
            json.dumps(
                dict(
                    brief="v1 + Amendment1",
                    modes=args.modes,
                    patterns=args.patterns,
                    pool=args.pool,
                    operation="full_frontend",
                    triples=12,
                    phases=36,
                    phase_seconds=args.seconds,
                    exclusive="gpus: 1x",
                    reference_fused_gather_quant=True,
                    reference_kernel_gather=False,
                )
            )
        )
        return
    for path in (args.output, args.power_output):
        if path.exists():
            raise FileExistsError("Preserve previous evidence: " + str(path))
    import torch
    import triton

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as front
    from ow_bench.fc1_source_fp8_gather_audit import SourceGatherAudit
    from ow_bench.power_sample import PowerSampler
    from op_tests.triton_tests.moe.moe_routing.test_routing_decode import tensors

    assert get_arch() == "gfx1250"
    sys.path.append(str(args.sglang_root))
    spec = importlib.util.spec_from_file_location(
        "codexB_topk_quant_served",
        args.sglang_root / "ow_bench/fc1_topk_source_quant_serving.py",
    )
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    routing = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    moe = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    gemm_kernel = moe._moe_gemm_a8w4_decode_gluon
    top_module = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    top_kernel = top_module._topk
    original_preprocess = front._gather_pad_static_fp8
    original_routing = routing.routing
    inputs = importlib.import_module("ow_bench.fc1_source_fp8_gather_inputs")
    weights = [inputs.weights(51 + i) for i in range(args.pool)]
    cases = {}
    for pattern in args.patterns:
        banks = []
        for bank in range(args.pool):
            gen = torch.Generator(device="cuda").manual_seed(13051 + bank)
            hidden = (
                torch.randn(
                    (168, 2880), device="cuda", dtype=torch.float32, generator=gen
                )
                * 0.1
            ).bfloat16()
            router = inputs.logits(pattern, gen)
            banks.append((hidden, router))
        cases[pattern] = banks
    a13 = torch.tensor(0.03125, dtype=torch.float32, device="cuda")
    a2 = torch.tensor(0.125, dtype=torch.float32, device="cuda")
    captured_routing = []

    def collect_routing(*pos, **kwargs):
        result = original_routing(*pos, **kwargs)
        captured_routing.append(result)
        return result

    def call(pattern, bank):
        hidden, router = cases[pattern][bank]
        captured_routing.clear()
        output = front.aiter_w4a8_gfx1250_forward(
            hidden_states=hidden,
            router_logits=router,
            topk=4,
            a13_scale=a13,
            a2_scale=a2,
            gemm1_alpha=1.702,
            gemm1_limit=7.0,
            **weights[bank][1],
        )
        assert len(captured_routing) == 1
        return (*tensors(captured_routing[0]), output)

    def exact(actual, expected):
        assert len(actual) == len(expected) == 10
        for a, b in zip(actual, expected):
            inputs.exact(a, b)

    @contextmanager
    def configured(mode):
        provided, preprocess_calls = [], []

        class TopAudit(gate.TopkQuantAudit):
            def __getitem__(self, grid):
                launch = super().__getitem__(grid)

                def checked(*pos, **kw):
                    if self.enabled:
                        provided.append(kw["QuantOut"])
                    return launch(*pos, **kw)

                return checked

        top_audit = TopAudit(top_kernel, mode)

        class GemmAudit(SourceGatherAudit):
            def __getitem__(self, grid):
                launch = super().__getitem__(grid)

                def checked(*pos, **kw):
                    bound = dict(zip(self.kernel.arg_names, pos)) | kw
                    if bound["APPLY_SWIGLU"] and mode:
                        assert len(provided) == self.fc1 + 1
                        assert bound["X"] is provided[self.fc1]
                    return launch(*pos, **kw)

                return checked

            def fusion_summary(self):
                assert top_audit.calls == self.fc1 == self.fc2
                assert len(preprocess_calls) == (0 if mode else self.fc1)
                assert len(provided) == (self.fc1 if mode else 0)
                return dict(
                    topk_source_quant=bool(mode),
                    topk_calls=top_audit.calls,
                    preprocess_calls=len(preprocess_calls),
                    supplied_output_identity_calls=len(provided),
                    warps=8,
                    source_fp8_gather=bool(front._SOURCE_FP8_GATHER),
                    effective_topk_quant_flag=bool(front._SOURCE_FP8_TOPK_QUANT),
                )

        def preprocess(*pos, **kw):
            assert not mode and pos[0].shape == (168, 2880)
            assert pos[1] is not None and pos[1].shape == (672,)
            assert pos[2] == 4 and pos[4] == 2944
            preprocess_calls.append(True)
            return original_preprocess(*pos, **kw)

        gemm_audit = GemmAudit(gemm_kernel, mode)
        with patch.object(front, "_SOURCE_FP8_GATHER", bool(mode)), patch.object(
            front, "_SOURCE_FP8_TOPK_QUANT", bool(mode)
        ), patch.object(moe, "_moe_gemm_a8w4_decode_gluon", gemm_audit), patch.object(
            top_module, "_topk", top_audit
        ), patch.object(
            front, "_gather_pad_static_fp8", preprocess
        ):
            yield gemm_audit

    def save(row):
        assert front._FUSED_GATHER_QUANT and not front._KERNEL_GATHER
        row["reference_fused_gather_quant"] = bool(front._FUSED_GATHER_QUANT)
        row["reference_kernel_gather"] = bool(front._KERNEL_GATHER)
        row["topk_source_quant"] = row.get(
            "source_fp8_gather", int(front._SOURCE_FP8_TOPK_QUANT)
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    with patch.object(front, "_SOURCE_FP8_GATHER", False), patch.object(
        front, "_SOURCE_FP8_TOPK_QUANT", False
    ), patch.object(routing, "is_tdm_avail", lambda: False), patch.object(
        routing, "_GPT_OSS_FUSED_ROUTING", True
    ), patch.object(
        routing, "_USE_HERD", False
    ), patch.object(
        routing, "routing", collect_routing
    ), patch.object(
        moe, "_32K_MOE_UP_ROW_TILES", True
    ), patch.object(
        moe, "_GPT_OSS_SPARSE_FC1_WMMA", True
    ), patch.object(
        moe, "_GPT_OSS_SPARSE_FC1_EPILOGUE", True
    ), patch.object(
        front, "_ZERO_PAD_FC1", True
    ), patch.object(
        front, "_ZERO_PAD_FC2_K", True
    ), patch.object(
        front, "_FUSED_GATHER_QUANT", bool(args.reference_fused_gather)
    ), patch.object(
        front, "_KERNEL_GATHER", False
    ):
        with configured(0):
            stock = {
                pattern: [call(pattern, bank) for bank in range(args.pool)]
                for pattern in args.patterns
            }
        histograms = {
            pattern: [list(result[1].tolist()) for result in stock[pattern]]
            for pattern in args.patterns
        }
        for mode in args.modes:
            with configured(mode) as ga:
                for pattern in args.patterns:
                    for bank in range(args.pool):
                        exact(call(pattern, bank), stock[pattern][bank])
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="correctness",
                        status="pass",
                        source_fp8_gather=mode,
                        patterns=args.patterns,
                        banks=args.pool,
                        routing_and_final_exact=True,
                        gemm_audit=ga.summary(),
                        fusion_audit=ga.fusion_summary(),
                    )
                )

        def capture(pattern):
            for bank in range(args.pool):
                call(pattern, bank)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = [call(pattern, i % args.pool) for i in range(args.calls)]
            for result in outputs:
                for tensor in result:
                    tensor.view(torch.uint8).fill_(0xA5)
            graph.replay()
            torch.cuda.synchronize()
            for i, result in enumerate(outputs):
                exact(result, stock[pattern][i % args.pool])
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            return graph, outputs

        def measure(pattern, mode, phase):
            with configured(mode) as ga:
                graph, outputs = capture(pattern)
                begin = time.time()
                deadline = time.monotonic() + args.seconds
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="phase_start",
                        phase=phase,
                        epoch_s=begin,
                        source_fp8_gather=mode,
                    )
                )
                samples = []
                gpu_ms = 0.0
                count = 0
                while time.monotonic() < deadline:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    start.record()
                    for _ in range(8):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    elapsed = start.elapsed_time(end)
                    gpu_ms += elapsed
                    count += 8 * args.calls
                    samples.append(elapsed * 1000 / (args.calls * 8))
                finish = time.time()
                save(
                    dict(
                        brief="v1 + Amendment1",
                        kind="phase_end",
                        phase=phase,
                        epoch_s=finish,
                        begin_epoch_s=begin,
                    )
                )
                for i, result in enumerate(outputs):
                    exact(result, stock[pattern][i % args.pool])
                graph.reset()
                return dict(
                    median_us=statistics.median(samples),
                    samples_us=samples,
                    start_epoch_s=begin,
                    end_epoch_s=finish,
                    gpu_ms=gpu_ms,
                    calls_per_sample=8 * args.calls,
                    calls=count,
                    source_fp8_gather=mode,
                    topk_source_quant=mode,
                    reference_fused_gather_quant=bool(front._FUSED_GATHER_QUANT),
                    reference_kernel_gather=bool(front._KERNEL_GATHER),
                    gemm_audit=ga.summary(),
                    fusion_audit=ga.fusion_summary(),
                )

        schedule = [(pattern, mode) for pattern in args.patterns for mode in args.modes]
        rng = random.Random(1205)
        with PowerSampler(args.power_output):
            for round_id in range(args.rounds):
                rng.shuffle(schedule)
                for pattern, mode in schedule:
                    name = f"r{round_id}_{pattern}_m{mode}"
                    a1 = measure(pattern, 0, name + "_A1")
                    b = measure(pattern, mode, name + "_B")
                    a2_result = measure(pattern, 0, name + "_A2")
                    save(
                        dict(
                            brief="v1 + Amendment1",
                            kind="energy_timing",
                            status="pass",
                            round=round_id,
                            pattern=pattern,
                            source_fp8_gather=mode,
                            batch=168,
                            pool=args.pool,
                            operation="full_frontend",
                            routing_histograms=histograms[pattern],
                            a_before=a1,
                            b_fused=b,
                            a_after=a2_result,
                            torch=torch.__version__,
                            triton=triton.__version__,
                            note="Gross full-card joules include idle; no serving claim from this kernel screen.",
                        )
                    )


if __name__ == "__main__":
    main()
