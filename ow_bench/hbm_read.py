"""BRIEF.md v1: one-partition streaming-read bandwidth and exact read checks.

Run on the controller's stack: python ow_bench/hbm_read.py --json /tmp/hbm.json
The controller supplies HIP_VISIBLE_DEVICES and workload-equivalent clocks.
"""

import argparse
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl


@triton.jit
def _fill_pattern(x, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = ((idx % 251) * 37 + 17) % 251
    tl.store(x + idx, value, idx < n)


@triton.jit
def _read_triton(x, sums, n, BLOCK: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + idx, idx < n, other=0, cache_modifier=CACHE).to(tl.uint32)
    tl.store(sums + pid, tl.sum(value, 0))


@g.jit
def _read_gluon(
    x, sums, n, BLOCK: gl.constexpr, WARPS: gl.constexpr,
    VECTOR: gl.constexpr, CACHE: gl.constexpr,
):
    pid = gl.program_id(0)
    idx = pid.to(gl.int64) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([VECTOR], [32], [WARPS], [0])
    )
    value = gl.load(x + idx, idx < n, other=0, cache_modifier=CACHE).to(gl.uint32)
    gl.store(sums + pid, gl.sum(value, 0))


@triton.jit
def _read_persistent(
    x, sums, n, GRID: tl.constexpr, BLOCK: tl.constexpr, CACHE: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.uint32)
    for start in range(pid.to(tl.int64) * BLOCK, n, GRID * BLOCK):
        idx = start + lane
        acc += tl.load(x + idx, idx < n, other=0, cache_modifier=CACHE).to(tl.uint32)
    tl.store(sums + pid, tl.sum(acc, 0))


def expected_sums(n, block, grid=None):
    """Exact sum per program, with uint32 wrap matching the device reduction."""
    period = (np.arange(251, dtype=np.int64) * 37 + 17) % 251
    prefix = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(period)))

    def cumulative(end):
        return (end // 251) * prefix[-1] + prefix[end % 251]

    count = math.ceil(n / block)
    ids = np.arange(count, dtype=np.int64)
    begin = ids * block
    values = cumulative(np.minimum(begin + block, n)) - cumulative(begin)
    if grid is not None:
        grouped = np.zeros(grid, dtype=np.int64)
        np.add.at(grouped, ids % grid, values)
        values = grouped
    return values.astype(np.uint32).view(np.int32)


def event_samples(call, repeats, inner, warmup):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(repeats)]
    for start, end in pairs:
        start.record()
        for _ in range(inner):
            call()
        end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) / inner for start, end in pairs]


def clock_snapshot():
    """Read telemetry without changing the controller's clock or power settings."""
    try:
        result = subprocess.run(
            ["rocm-smi", "--showclocks", "--showpower", "--showtemp", "--json"],
            capture_output=True, text=True, timeout=10,
        )
        return {"returncode": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"unavailable": str(exc)}


def validate_cpu():
    for n in (1, 250, 251, 252, 1023, 1024, 1025, 8193):
        data = (np.arange(n, dtype=np.int64) * 37 + 17) % 251
        for block in (64, 256, 1024):
            chunks = np.array([data[i:i + block].sum() for i in range(0, n, block)],
                              dtype=np.int64)
            np.testing.assert_array_equal(expected_sums(n, block), chunks.astype(np.int32))
            for grid in (1, 3, 8):
                direct = np.zeros(grid, dtype=np.int64)
                np.add.at(direct, np.arange(len(chunks)) % grid, chunks)
                np.testing.assert_array_equal(expected_sums(n, block, grid), direct)
    n = 2**32 + 13
    period = (np.arange(251, dtype=np.int64) * 37 + 17) % 251
    total = (n // 251) * int(period.sum()) + int(period[:n % 251].sum())
    wrapped = np.array([total], dtype=np.int64).astype(np.uint32).view(np.int32)
    np.testing.assert_array_equal(expected_sums(n, 65536, 1), wrapped)
    print("BRIEF v1: CPU expected-sum, tail, persistent-grid, and >4GiB index checks passed")


def validate_offline():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.experimental.gluon._runtime import GluonASTSource

    target = GPUTarget("hip", "gfx1250", 32)
    for dtype in ("*u8", "*fp32"):
        variants = [
            (_fill_pattern, {"x": dtype, "n": "i64"}, {"BLOCK": 4096}, ASTSource),
            (_read_triton, {"x": dtype, "sums": "*i32", "n": "i64"},
             {"BLOCK": 4096, "CACHE": ""}, ASTSource),
            (_read_gluon, {"x": dtype, "sums": "*i32", "n": "i64"},
             {"BLOCK": 4096, "WARPS": 4, "VECTOR": 4, "CACHE": ""}, GluonASTSource),
            (_read_persistent, {"x": dtype, "sums": "*i32", "n": "i64"},
             {"GRID": 768, "BLOCK": 4096, "CACHE": ""}, ASTSource),
        ]
        for fn, signature, constants, source_type in variants:
            compiled = triton.compile(source_type(fn, signature, constexprs=constants),
                                      target=target, options={"num_warps": 4, "num_stages": 1})
            print(json.dumps({"brief": "v1", "offline": True, "triton": triton.__version__,
                              "kernel": fn.__name__, "dtype": dtype,
                              "metadata": str(compiled.metadata)}), flush=True)


def validate_gpu_tail(device):
    for dtype in (torch.uint8, torch.float32):
        n, block, grid = 12345, 4096, 3
        x = torch.empty(n, dtype=dtype, device=device)
        _fill_pattern[(triton.cdiv(n, block),)](x, n, BLOCK=block)
        for backend in ("triton", "gluon", "persistent"):
            count = grid if backend == "persistent" else triton.cdiv(n, block)
            sums = torch.empty(count, dtype=torch.int32, device=device)
            if backend == "triton":
                _read_triton[(count,)](x, sums, n, BLOCK=block, CACHE="", num_warps=4)
            elif backend == "gluon":
                _read_gluon[(count,)](x, sums, n, BLOCK=block, WARPS=4, VECTOR=4,
                                       CACHE="", num_warps=4)
            else:
                _read_persistent[(count,)](x, sums, n, GRID=grid, BLOCK=block,
                                             CACHE="", num_warps=4, num_stages=1)
            np.testing.assert_array_equal(sums.cpu().numpy(),
                                          expected_sums(n, block, grid if backend == "persistent" else None))
    print("BRIEF v1: GPU partial-tile checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes-gib", nargs="+", type=float, default=[0.5, 1, 2, 4])
    parser.add_argument("--blocks", nargs="+", type=int, default=[4096, 16384, 65536])
    parser.add_argument("--warps", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--dtypes", nargs="+", choices=["fp32", "uint8"], default=["fp32", "uint8"])
    parser.add_argument("--backends", nargs="+", choices=["triton", "gluon", "persistent"],
                        default=["triton", "gluon", "persistent"])
    parser.add_argument("--cache", default="", choices=["", ".cg"])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--offline-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        validate_cpu()
        return
    if args.offline_check:
        validate_offline()
        return
    if not torch.cuda.is_available():
        raise RuntimeError("A controller-scheduled GPU stack is required")
    if any(size <= 0 for size in args.sizes_gib):
        parser.error("sizes must be positive")
    if any(block < 32 or block & (block - 1) for block in args.blocks):
        parser.error("blocks must be powers of two, at least 32")
    if any(warps not in (1, 2, 4, 8) for warps in args.warps):
        parser.error("warps must be 1, 2, 4, or 8")
    if min(args.repeats, args.inner) < 1 or args.warmup < 0:
        parser.error("repeats and inner must be positive; warmup must be nonnegative")
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    validate_gpu_tail(device)
    result = {
        "brief": "v1", "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "torch": torch.__version__, "triton": triton.__version__, "hip": torch.version.hip,
        "device": str(props), "clock_before": clock_snapshot(), "samples": [],
        "units": "read bytes / elapsed seconds / 1e12; decimal TB/s, binary GiB allocations",
        "conditions": "controller must confirm workload-equivalent clocks; no clock writes here",
    }
    for size in args.sizes_gib:
        for dtype_name in args.dtypes:
            dtype = torch.float32 if dtype_name == "fp32" else torch.uint8
            nbytes = int(size * 2**30)
            n = nbytes // torch.empty((), dtype=dtype).element_size()
            x = torch.empty(n, dtype=dtype, device=device)
            _fill_pattern[(triton.cdiv(n, 4096),)](x, n, BLOCK=4096, num_warps=4)
            for block in args.blocks:
                for warps in args.warps:
                    for backend in args.backends:
                        persistent_grid = props.multi_processor_count * 8 if backend == "persistent" else None
                        grid = persistent_grid or triton.cdiv(n, block)
                        sums = torch.empty(grid, dtype=torch.int32, device=device)
                        if backend == "triton":
                            call = lambda: _read_triton[(grid,)](
                                x, sums, n, BLOCK=block, CACHE=args.cache, num_warps=warps,
                            )
                        elif backend == "gluon":
                            call = lambda: _read_gluon[(grid,)](
                                x, sums, n, BLOCK=block, WARPS=warps, VECTOR=4,
                                CACHE=args.cache, num_warps=warps,
                            )
                        else:
                            call = lambda: _read_persistent[(grid,)](
                                x, sums, n, GRID=grid, BLOCK=block, CACHE=args.cache,
                                num_warps=warps, num_stages=1,
                            )
                        call()
                        np.testing.assert_array_equal(sums.cpu().numpy(), expected_sums(n, block, persistent_grid))
                        samples = event_samples(call, args.repeats, args.inner, args.warmup)
                        np.testing.assert_array_equal(sums.cpu().numpy(), expected_sums(n, block, persistent_grid))
                        median_ms = statistics.median(samples)
                        row = {"gib": size, "nbytes": x.numel() * x.element_size(),
                               "dtype": dtype_name, "backend": backend, "block": block,
                               "warps": warps, "grid": grid, "cache": args.cache,
                               "verified": True, "samples_ms": samples, "median_ms": median_ms,
                               "tb_s": x.numel() * x.element_size() / median_ms / 1e9}
                        result["samples"].append(row)
                        print(json.dumps(row), flush=True)
                        if args.json:
                            args.json.write_text(json.dumps(result, indent=2) + "\n")
            del x, sums
    result["clock_after"] = clock_snapshot()
    result["best_by_size_dtype"] = [
        max([row for row in result["samples"] if row["gib"] == size and row["dtype"] == dtype],
            key=lambda row: row["tb_s"])
        for size in args.sizes_gib for dtype in args.dtypes
    ]
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"best_by_size_dtype": result["best_by_size_dtype"]}), flush=True)


if __name__ == "__main__":
    main()
