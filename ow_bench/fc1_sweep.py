# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1
"""Sweep FC1 tiles and paired row groups through the public gfx1250 wrapper."""

import argparse
import importlib
import itertools
import json
import random
import statistics
import sys
from pathlib import Path
from unittest.mock import patch


class LaunchAudit:
    """Check actual FC1 launch values before eager execution or graph capture."""

    fields = {
        "block_m": "BLOCK_M",
        "block_n": "BLOCK_N",
        "block_k": "BLOCK_K",
        "num_buffers": "NUM_BUFFERS",
        "num_warps": "num_warps",
        "waves_per_eu": "waves_per_eu",
        "row_tile_factor": "ROW_TILE_FACTOR",
    }

    def __init__(self, kernel, expected):
        self.kernel = kernel
        self.expected = {key: expected[key] for key in self.fields}
        self.launches = 0
        self.observed = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*args, **kwargs):
            bound = dict(zip(self.kernel.arg_names, args))
            bound.update(kwargs)
            if bound["APPLY_SWIGLU"]:
                actual = {key: bound[name] for key, name in self.fields.items()}
                self.launches += 1
                if actual not in self.observed:
                    self.observed.append(actual)
                assert bound["N"] == 3072 and bound["K"] == 2944
                assert (
                    actual == self.expected
                ), f"FC1 launch mismatch: expected {self.expected}, got {actual}"
            return launch(*args, **kwargs)

        return checked

    def summary(self):
        assert self.launches > 0, "No audited FC1 launch occurred"
        return dict(launches=self.launches, observed_configs=self.observed)


def effective_config(config, paired):
    """Resolve the tested c168 wrapper's paired-row config transformation."""
    resolved = dict(config)
    if paired:
        tiles = resolved["up_row_tiles"]
        resolved.update(
            block_n=tiles["block_n"],
            block_k=tiles["block_k"],
            num_buffers=min(
                tiles["num_buffers"], (2944 + tiles["block_k"] - 1) // tiles["block_k"]
            ),
            row_tile_factor=tiles["factor"],
        )
    else:
        resolved["row_tile_factor"] = 1
    resolved["block_m"] *= resolved["row_tile_factor"]
    return resolved


def bounded_reference(reference, scale):
    """Model FP8 finite saturation in the independently computed FC1 output."""
    bound = 448.0 * scale
    return reference.clamp(-bound, bound)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-n", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--block-k", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--buffers", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--warps", nargs="+", type=int, default=[4])
    parser.add_argument("--row-tiles", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--batch", type=int, default=168)
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--replays", type=int, default=7)
    parser.add_argument(
        "--patterns",
        nargs="+",
        choices=["random", "uniform", "tied", "skewed", "concentrated"],
        default=["random", "uniform", "tied", "skewed", "concentrated"],
    )
    parser.add_argument("--timing-patterns", nargs="+", default=["random", "skewed"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or args.batch > 256:
        parser.error("--batch must be in [1, 256]")
    if any(x not in (64, 128, 256, 512) for x in args.block_n):
        parser.error("--block-n must use 64, 128, 256 or 512")
    if any(x not in (128, 256, 512) for x in args.block_k):
        parser.error("--block-k must use 128, 256 or 512")
    if any(x not in (1, 2, 3) for x in args.buffers):
        parser.error("--buffers must use 1, 2 or 3")
    if any(x not in (2, 4) for x in args.warps):
        parser.error("--warps must use 2 or 4")
    if any(x not in (1, 2) for x in args.row_tiles):
        parser.error("--row-tiles must use 1 or 2")
    if args.batch != 168 and 2 in args.row_tiles:
        parser.error("paired row groups require the existing c168 serving guard")
    if min(args.pool, args.calls, args.replays) < 1 or args.calls % args.pool:
        parser.error("pool/calls/replays must be positive and calls a multiple of pool")
    if any(x not in args.patterns for x in args.timing_patterns):
        parser.error("timing patterns must be included in --patterns")
    return args


def candidates(args):
    grid = []
    for bn, bk, buffers, warps, factor in itertools.product(
        args.block_n, args.block_k, args.buffers, args.warps, args.row_tiles
    ):
        bm = 16 * factor
        lds = buffers * (bm * (bk + 16) + bn * bk // 2 + bn * bk // 32 + 1024)
        lds += bm * (bn // 2 + 16) + 4096
        if lds <= 128 * 1024:
            grid.append(
                dict(
                    block_n=bn,
                    block_k=bk,
                    num_buffers=buffers,
                    num_warps=warps,
                    row_tile_factor=factor,
                    estimated_lds_bytes=lds,
                )
            )
    random.Random(1205).shuffle(grid)
    return grid


def main():
    args = parse_args()
    grid = candidates(args)
    if args.describe:
        print(
            json.dumps(
                dict(brief="v1", shape=[args.batch * 4, 3072, 2944], candidates=grid)
            )
        )
        return
    if args.output.exists():
        raise FileExistsError(
            "Use a new output path; previous measurements are preserved"
        )

    import torch
    import triton

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import (
        assert_exact,
        down,
        make_inputs,
        make_weights,
        up,
    )
    from op_tests.triton_tests.utils.mxfp_ref import upcast_from_mxfp

    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    routing_mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    routing_mod.is_tdm_avail = lambda: False
    stock_config = mod.get_kernel_config_gluon
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save(record):
        with args.output.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    weights = [make_weights(51 + idx) for idx in range(args.pool)]
    cases = {pattern: make_inputs(args.batch, pattern) for pattern in args.patterns}

    # Regenerate the original packed bank before either shared shuffle helper.
    gen = torch.Generator(device="cuda").manual_seed(51)
    raw = torch.randint(
        0, 256, (128, 3072, 1536), dtype=torch.uint8, device="cuda", generator=gen
    )
    raw[:, 2880:, :] = 0
    raw[:, :, 1440:] = 0
    scales = torch.randint(
        120, 125, (128, 3072, 96), dtype=torch.uint8, device="cuda", generator=gen
    )
    bias = (
        torch.randn((128, 3072), dtype=torch.float32, device="cuda", generator=gen)
        * 0.01
    )
    bias[:, 2880:] = 0
    assert torch.equal(bias, weights[0][0][2])
    reference_weight = upcast_from_mxfp(raw, scales, torch.bfloat16, axis=-1)[
        :, :, :2944
    ].transpose(-1, -2)
    del raw, scales

    def call(bank, case, full_moe=False):
        intermediate = up(mod.moe_gemm_a8w4, case, weights[bank])
        if full_moe:
            return down(mod.moe_gemm_a8w4, intermediate, case, weights[bank], True)
        return intermediate

    mod._32K_MOE_UP_ROW_TILES = True
    baseline_config = stock_config(
        args.batch * 4, 3072, 2944, next(iter(cases.values()))[2]
    )
    baseline_effective = effective_config(baseline_config, args.batch == 168)
    kernel = mod._moe_gemm_a8w4_decode_gluon
    audit = LaunchAudit(kernel, baseline_effective)
    with patch.object(mod, "_moe_gemm_a8w4_decode_gluon", audit):
        stock = {
            pattern: [
                [call(bank, case, full) for full in (False, True)]
                for bank in range(args.pool)
            ]
            for pattern, case in cases.items()
        }
    reference = {}
    for pattern, case in cases.items():
        x, scale, rd, _ = case
        raw_reference = mod.moe_gemm_torch(
            x.float() * scale,
            reference_weight,
            bias,
            rd,
            apply_swiglu=True,
            alpha=1.702,
            limit=7.0,
        )
        actual = stock[pattern][0][0].float() * scale
        assert bool(torch.isfinite(raw_reference).all())
        reference[pattern] = bounded_reference(raw_reference, scale)
        raw_error = (actual - raw_reference).abs()
        bounded_error = (actual - reference[pattern]).abs()
        mismatch = bounded_error > 0.02 + 0.07 * reference[pattern].abs()
        coordinates = torch.nonzero(raw_error > 0.02 + 0.07 * raw_reference.abs())[:8]
        diagnostic = dict(
            brief="v1",
            kind="reference_check",
            pattern=pattern,
            baseline_config=baseline_config,
            effective_config=baseline_effective,
            launch_audit=audit.summary(),
            saturation_bound=float(448 * scale),
            saturated_elements=int((raw_reference.abs() > 448 * scale).sum().item()),
            raw_mismatches=int(
                (raw_error > 0.02 + 0.07 * raw_reference.abs()).sum().item()
            ),
            bounded_mismatches=int(mismatch.sum().item()),
            examples=[
                dict(
                    index=idx.tolist(),
                    stock=float(actual[tuple(idx)]),
                    raw_reference=float(raw_reference[tuple(idx)]),
                    bounded_reference=float(reference[pattern][tuple(idx)]),
                )
                for idx in coordinates
            ],
        )
        save(diagnostic)
        torch.testing.assert_close(
            actual,
            reference[pattern],
            rtol=0.07,
            atol=0.02,
            msg=f"Stock FC1 reference gate: {pattern}; {diagnostic}",
        )
    del reference_weight
    if args.reference_only:
        return

    def bench(case, expected, full_moe):
        for bank in range(args.pool):
            call(bank, case, full_moe)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [
                call(idx % args.pool, case, full_moe) for idx in range(args.calls)
            ]
        for out in outputs:
            out.view(torch.uint8).fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize()
        for idx, out in enumerate(outputs):
            assert_exact(out, expected[idx % args.pool][int(full_moe)])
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
            values.append(start.elapsed_time(end) * 1000 / args.calls)
        for idx, out in enumerate(outputs):
            assert_exact(out, expected[idx % args.pool][int(full_moe)])
        graph.reset()
        return dict(median_us=statistics.median(values), samples_us=values)

    def timings():
        return {
            pattern: dict(
                fc1=bench(cases[pattern], stock[pattern], False),
                full_moe=bench(cases[pattern], stock[pattern], True),
            )
            for pattern in args.timing_patterns
        }

    def configured(candidate):
        def get_config(*pos, **kw):
            cfg = stock_config(*pos, **kw)
            if pos[1:3] == (3072, 2944):
                cfg = dict(cfg)
                cfg.update(
                    block_n=candidate["block_n"],
                    block_k=candidate["block_k"],
                    num_buffers=candidate["num_buffers"],
                    num_warps=candidate["num_warps"],
                    persistent_iters=1,
                )
                if candidate["row_tile_factor"] == 2:
                    cfg["up_row_tiles"] = dict(
                        factor=2,
                        block_n=cfg["block_n"],
                        block_k=cfg["block_k"],
                        num_buffers=cfg["num_buffers"],
                    )
            return cfg

        return get_config

    common = dict(
        brief="v1",
        batch=args.batch,
        pool=args.pool,
        shape=[args.batch * 4, 3072, 2944],
        torch=torch.__version__,
        triton=triton.__version__,
        baseline_config=baseline_config,
        routing={
            pattern: dict(
                active_experts=int((case[2].expt_hist > 0).sum().item()),
                tiles16=int(((case[2].expt_hist + 15) // 16).sum().item()),
                tiles32=int(((case[2].expt_hist + 31) // 32).sum().item()),
            )
            for pattern, case in cases.items()
        },
    )
    audit = LaunchAudit(kernel, baseline_effective)
    with patch.object(mod, "_moe_gemm_a8w4_decode_gluon", audit):
        baseline_timing = timings()
    save(
        dict(
            common,
            kind="baseline_before",
            effective_config=baseline_effective,
            launch_audit=audit.summary(),
            timings=baseline_timing,
        )
    )
    for candidate in grid:
        record = dict(common, kind="candidate", candidate=candidate)
        get_config = configured(candidate)
        effective = effective_config(
            get_config(args.batch * 4, 3072, 2944, next(iter(cases.values()))[2]),
            candidate["row_tile_factor"] == 2,
        )
        record["effective_config"] = effective
        audit = LaunchAudit(kernel, effective)
        try:
            with patch.object(mod, "get_kernel_config_gluon", get_config), patch.object(
                mod, "_32K_MOE_UP_ROW_TILES", candidate["row_tile_factor"] == 2
            ), patch.object(mod, "_moe_gemm_a8w4_decode_gluon", audit):
                for pattern, case in cases.items():
                    actual = call(0, case)
                    assert_exact(actual, stock[pattern][0][0])
                    torch.testing.assert_close(
                        actual.float() * case[1],
                        reference[pattern],
                        rtol=0.07,
                        atol=0.02,
                    )
                    assert_exact(call(0, case, True), stock[pattern][0][1])
                record.update(status="pass", timings=timings())
                record["launch_audit"] = audit.summary()
        except Exception as error:
            record.update(status="fail", error=str(error)[-4000:])
            record["launch_audit"] = dict(
                launches=audit.launches, observed_configs=audit.observed
            )
        save(record)
    audit = LaunchAudit(kernel, baseline_effective)
    with patch.object(mod, "_moe_gemm_a8w4_decode_gluon", audit):
        baseline_timing = timings()
    save(
        dict(
            common,
            kind="baseline_after",
            effective_config=baseline_effective,
            launch_audit=audit.summary(),
            timings=baseline_timing,
        )
    )


if __name__ == "__main__":
    main()
