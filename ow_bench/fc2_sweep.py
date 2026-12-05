# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1
"""Measure gpt-oss TP2 FC2 candidates through the public MoE wrapper.

The serving layout is N2880, K1536 (1440 live), E128 and top4. Candidate
launch values are experimental CLI inputs. They do not change shipped configs.
Each candidate is checked against both the stock wrapper and a dequantized
Torch reference. Graph timing rotates weights to avoid an L2-resident result.
"""

import argparse
import importlib
import itertools
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch


class LaunchAudit:
    """Validate the actual decode launch, including positional constexprs.

    Host callbacks run during eager/capture setup; event timing measures only
    graph replay. No tensor contents or addresses are recorded.
    """

    fields = {
        "block_n": "BLOCK_N",
        "block_k": "BLOCK_K",
        "num_buffers": "NUM_BUFFERS",
        "num_warps": "num_warps",
        "waves_per_eu": "waves_per_eu",
    }

    def __init__(self, kernel, expected):
        self.kernel = kernel
        self.expected = {field: expected[field] for field in self.fields}
        self.launches = 0
        self.observed = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*args, **kwargs):
            bound = dict(zip(self.kernel.arg_names, args))
            bound.update(kwargs)
            actual = {field: bound[name] for field, name in self.fields.items()}
            self.launches += 1
            if actual not in self.observed:
                self.observed.append(actual)
            assert (
                actual == self.expected
            ), f"Decode launch override mismatch: expected {self.expected}, got {actual}"
            assert bound["N"] == 2880 and bound["K"] == 1536
            assert bound["BLOCK_M"] == 16 and not bound["APPLY_SWIGLU"]
            return launch(*args, **kwargs)

        return checked

    def summary(self):
        assert self.launches > 0, "No audited FC2 decode launch occurred"
        return dict(launches=self.launches, observed_configs=self.observed)


def override_config(stock_config, candidate):
    """Temporary shape-specific override; production tables are unchanged."""

    def get_config(*pos, **kw):
        config = dict(stock_config(*pos, **kw))
        n = pos[1] if len(pos) > 1 else kw["n"]
        k = pos[2] if len(pos) > 2 else kw["k"]
        if (n, k) == (2880, 1536):
            config.update(candidate)
            config["num_buffers"] = min(
                config["num_buffers"], 1536 // config["block_k"]
            )
        return config

    return get_config


def candidates(args):
    """Build the requested launch grid; reject tiles above the LDS estimate."""
    result = []
    for bn, bk, buffers, warps, waves in itertools.product(
        args.block_n, args.block_k, args.buffers, args.warps, args.waves
    ):
        # Include shared padding, the output tile and a margin for compiler use.
        lds = buffers * (16 * (bk + 16) + bn * bk // 2 + bn * bk // 32 + 1024)
        lds += 16 * (bn + 8) * 2 + 4096
        if lds <= args.max_lds_kib * 1024:
            result.append(
                dict(
                    block_n=bn,
                    block_k=bk,
                    num_buffers=buffers,
                    num_warps=warps,
                    waves_per_eu=waves,
                )
            )
    random.Random(1205).shuffle(result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-n", nargs="+", type=int, required=True)
    parser.add_argument("--block-k", nargs="+", type=int, required=True)
    parser.add_argument("--buffers", nargs="+", type=int, required=True)
    parser.add_argument("--warps", nargs="+", type=int, required=True)
    parser.add_argument("--waves", nargs="+", type=int, required=True)
    parser.add_argument("--max-lds-kib", type=int, default=128)
    parser.add_argument("--batch", type=int, default=168)
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=["random", "skewed", "concentrated"],
        choices=["random", "uniform", "tied", "skewed", "concentrated"],
    )
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--graph-calls", type=int, default=48)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--timing-patterns", nargs="+")
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if any(bn not in (64, 128, 256, 512) for bn in args.block_n):
        parser.error("block N must be 64, 128, 256 or 512")
    if any(bk not in (128, 256, 512) for bk in args.block_k):
        parser.error("block K must be 128, 256 or 512")
    if any(v < 1 or v > 4 for v in args.buffers):
        parser.error("buffers must be in [1, 4]")
    if any(v not in (2, 4) for v in args.warps):
        parser.error("this decode kernel supports 2 or 4 warps")
    if any(v < 0 or v > 4 for v in args.waves):
        parser.error("waves must be in [0, 4]")
    if min(args.pool, args.graph_calls, args.replays, args.batch) < 1:
        parser.error("pool, calls, replays and batch must be positive")
    if args.graph_calls % args.pool:
        parser.error("graph calls must be a multiple of pool size")
    if args.batch > 256:
        parser.error("this harness checks BM16 decode batches up to 256")
    args.timing_patterns = args.timing_patterns or [args.patterns[0]]
    if any(name not in args.patterns for name in args.timing_patterns):
        parser.error("timing patterns must also be present in --patterns")
    return args


def main():
    args = parse_args()
    grid = candidates(args)
    if args.describe:
        print(
            json.dumps(
                dict(brief="v1", shape=[args.batch * 4, 2880, 1536], candidates=grid),
                indent=2,
            )
        )
        return

    import torch
    import triton
    from aiter.ops.shuffle import moe_shuffle_weight
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from aiter.ops.triton.utils.shuffle import moe_weight_decode_view, shuffle_scale_moe
    from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import make_inputs
    from op_tests.triton_tests.utils.mxfp_ref import upcast_from_mxfp

    if get_arch() not in ("gfx1250", "gfx1250-strict"):
        raise RuntimeError("FC2 sweep requires gfx1250")
    if args.output.exists():
        raise FileExistsError(
            "Use a new output path; previous measurements are preserved"
        )
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    # Match the serving path and the existing real-shape tests.
    routing_mod.is_tdm_avail = lambda: False
    stock_config = mod.get_kernel_config_gluon
    torch.manual_seed(1205)
    torch.backends.cuda.matmul.allow_tf32 = False

    def make_weight(seed, keep_reference=False):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        raw = torch.randint(
            0, 256, (128, 3072, 768), device="cuda", dtype=torch.uint8, generator=gen
        )
        raw[:, 2880:, :] = 0
        raw[:, :, 720:] = 0
        scales = torch.randint(
            120, 125, (128, 3072, 48), device="cuda", dtype=torch.uint8, generator=gen
        )
        bias = (
            torch.randn((128, 2880), device="cuda", dtype=torch.float32, generator=gen)
            * 0.01
        )
        reference = None
        if keep_reference:
            reference = upcast_from_mxfp(raw, scales, torch.bfloat16, axis=-1)
            reference = reference[:, :2880, :].transpose(-1, -2)
        weight = moe_weight_decode_view(moe_shuffle_weight(raw, 128))[:, :, :180]
        ws, layout = shuffle_scale_moe(
            scales.transpose(-1, -2), scale_kwidth=4, return_layout=True
        )
        return (weight, ws[:, :, :90], bias, layout), reference

    weights = []
    reference_weight = None
    for idx in range(args.pool):
        weight, reference = make_weight(51 + idx, keep_reference=(idx == 0))
        weights.append(weight)
        if reference is not None:
            reference_weight = reference

    def make_case(pattern):
        _, scale, rd, scatter = make_inputs(args.batch, pattern)
        gen = torch.Generator(device="cuda").manual_seed(9000 + args.batch)
        x = (
            torch.randn(
                (args.batch * 4, 1536),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.1
        )
        x[:, 1440:] = 0
        x = (x.float() / scale).to(torch.float8_e4m3fn)
        return x, scale, rd, scatter

    def call(weight, case, scatter_output):
        w, ws, bias, layout = weight
        x, scale, rd, scatter = case
        return mod.moe_gemm_a8w4(
            x,
            w,
            None,
            ws,
            scale,
            None,
            bias,
            rd,
            scatter_indx=scatter if scatter_output else None,
            gammas=rd.gate_scal,
            swizzle_mx_scale=layout,
            out_dtype=torch.bfloat16,
            preshuffled=True,
            backend="gluon",
        )

    cases = {name: make_case(name) for name in args.patterns}
    stock_banks = {
        name: [
            [call(weight, case, scatter) for scatter in (False, True)]
            for weight in weights
        ]
        for name, case in cases.items()
    }
    stock = {name: banks[0] for name, banks in stock_banks.items()}
    references = {}
    for name, case in cases.items():
        x, scale, rd, scatter = case
        stage = mod.moe_gemm_torch(
            x.float() * scale, reference_weight, weights[0][2], rd, gammas=rd.gate_scal
        )
        stage = stage.to(torch.bfloat16)
        final = stage[scatter.long().view(-1, 4)].float().sum(1).to(torch.bfloat16)
        references[name] = (stage, final)
        for actual, expected in zip(stock[name], references[name]):
            torch.testing.assert_close(
                actual.float(), expected.float(), rtol=0.02, atol=0.02
            )
    del reference_weight

    def bench(scatter_output, pattern):
        case = cases[pattern]
        for weight in weights:
            call(weight, case, scatter_output)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        outputs = []
        with torch.cuda.graph(graph):
            for idx in range(args.graph_calls):
                outputs.append(call(weights[idx % args.pool], case, scatter_output))
        for out in outputs:
            out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

        def check_outputs():
            for idx, out in enumerate(outputs):
                expected = stock_banks[pattern][idx % args.pool][int(scatter_output)]
                torch.testing.assert_close(
                    out.float(), expected.float(), rtol=0.02, atol=0.02
                )
                if args.require_exact:
                    assert torch.equal(
                        out.view(torch.uint8), expected.view(torch.uint8)
                    )

        check_outputs()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        values = []
        for _ in range(args.replays):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            values.append(start.elapsed_time(end) * 1000 / args.graph_calls)
        check_outputs()
        return dict(median_us=sorted(values)[len(values) // 2], samples_us=values)

    def time_pair():
        timings = {}
        for pattern in args.timing_patterns:
            stage, final = bench(False, pattern), bench(True, pattern)
            timings[pattern] = dict(
                stage_us=stage["median_us"],
                final_us=final["median_us"],
                stage_samples_us=stage["samples_us"],
                final_samples_us=final["samples_us"],
            )
        first = timings[args.timing_patterns[0]]
        return dict(first, timing_patterns=timings)

    def save(record):
        with args.output.open("a") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    common = dict(
        brief="v1",
        batch=args.batch,
        shape=[args.batch * 4, 2880, 1536],
        pool=args.pool,
        torch=torch.__version__,
        triton=triton.__version__,
        baseline_config=stock_config(
            args.batch * 4, 2880, 1536, next(iter(cases.values()))[2]
        ),
    )
    kernel = mod._moe_gemm_a8w4_decode_gluon
    baseline_audit = LaunchAudit(kernel, common["baseline_config"])
    with patch.object(mod, "_moe_gemm_a8w4_decode_gluon", baseline_audit):
        timing = time_pair()
    save(
        dict(
            common,
            kind="baseline_before",
            launch_audit=baseline_audit.summary(),
            **timing,
        )
    )
    for candidate in grid:
        record = dict(common, candidate=candidate, kind="candidate")
        get_config = override_config(stock_config, candidate)
        effective = get_config(
            args.batch * 4, 2880, 1536, next(iter(cases.values()))[2]
        )
        audit = LaunchAudit(kernel, effective)
        record["effective_config"] = effective
        try:
            with patch.object(mod, "get_kernel_config_gluon", get_config), patch.object(
                mod, "_moe_gemm_a8w4_decode_gluon", audit
            ):
                errors = []
                for name, case in cases.items():
                    for idx, scatter in enumerate((False, True)):
                        actual = call(weights[0], case, scatter)
                        for target in (stock[name][idx], references[name][idx]):
                            torch.testing.assert_close(
                                actual.float(), target.float(), rtol=0.02, atol=0.02
                            )
                        if args.require_exact:
                            assert torch.equal(
                                actual.view(torch.uint8),
                                stock[name][idx].view(torch.uint8),
                            )
                        diff = actual.float() - stock[name][idx].float()
                        errors.append(
                            dict(
                                pattern=name,
                                scatter=scatter,
                                max_abs=diff.abs().max().item(),
                                rms=diff.square().mean().sqrt().item(),
                                exact=torch.equal(actual, stock[name][idx]),
                            )
                        )
                record.update(status="pass", errors=errors, **time_pair())
                record["launch_audit"] = audit.summary()
        except Exception as error:
            record.update(status="fail", error=str(error)[:4000])
            record["launch_audit"] = dict(
                launches=audit.launches, observed_configs=audit.observed
            )
        save(record)
    baseline_audit = LaunchAudit(kernel, common["baseline_config"])
    with patch.object(mod, "_moe_gemm_a8w4_decode_gluon", baseline_audit):
        timing = time_pair()
    save(
        dict(
            common,
            kind="baseline_after",
            launch_audit=baseline_audit.summary(),
            **timing,
        )
    )


if __name__ == "__main__":
    # A copied checkout need not be installed to import its test scaffolding.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
