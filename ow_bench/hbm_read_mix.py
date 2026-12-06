"""BRIEF.md v1 + Amendment1: diagnostic streaming reads with verified VALU work.

Arithmetic intensity is imposed in the read kernel, not by a second workload.
These are observed rates for this load/compute/reduction mix, not HBM ceilings
or estimates of serving speedups. No clocks or power limits are changed.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
import triton
import triton.language as tl

from ow_bench.power_sample import PowerSampler

BLOCK = 16384
WARPS = 8
GUARD = 256
SENTINEL = 0x1234ABCD
VARIANTS = {"stock-control": 0, "fma4": 4, "fma16": 16, "fma64": 64}
SIZES = (2**30, 2**32)
TAIL_LENGTHS = (1, 250, 251, 252, 16383, 16384, 16385, 32769)
BASELINE = "8baf72f61b89145aa36adb1181811947f3340a49"


@triton.jit(do_not_specialize=["n", "bias"])
def fill_pattern(x, n, bias, TILE: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    value = ((idx % 251) * 37 + 17) % 251 + bias
    tl.store(x + idx, value.to(tl.float32), idx < n)


@triton.jit(do_not_specialize=["n", "pairs"])
def read_mix(
    x, sums, n, pairs, BLOCK: tl.constexpr, MIX: tl.constexpr, FULL: tl.constexpr
):
    pid = tl.program_id(0)
    idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if FULL:
        value = tl.load(x + idx, cache_modifier=".cg")
    else:
        value = tl.load(x + idx, idx < n, other=0, cache_modifier=".cg")
    if MIX:
        for _ in range(pairs):
            # For our small integral FP32 pattern both FMA results are exact.
            # Inline assembly retains the work even though the pair is identity.
            value = tl.inline_asm_elementwise(
                "v_fma_f32 $0, $1, 2.0, 1.0\n\t" "v_fma_f32 $0, $0, 0.5, -0.5",
                constraints="=v,v",
                args=[value],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
    tl.store(sums + pid, tl.sum(value.to(tl.uint32), 0))


def expected_sums(n, bias, block=BLOCK):
    period = (np.arange(251, dtype=np.int64) * 37 + 17) % 251 + bias
    prefix = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(period)))

    def cumulative(end):
        return end // 251 * prefix[-1] + prefix[end % 251]

    starts = np.arange(math.ceil(n / block), dtype=np.int64) * block
    return (cumulative(np.minimum(starts + block, n)) - cumulative(starts)).astype(
        np.int32
    )


def validate_cpu():
    cases = 0
    values = np.arange(0, 269, dtype=np.float32)
    for pairs in (0, 1, 4, 16, 64):
        result = values.copy()
        for _ in range(pairs):
            first = (result.astype(np.float64) * 2 + 1).astype(np.float32)
            result = (first.astype(np.float64) * 0.5 - 0.5).astype(np.float32)
        np.testing.assert_array_equal(result.view(np.uint32), values.view(np.uint32))
        cases += 1
    for n in TAIL_LENGTHS:
        for bias in (1, 17):
            data = (np.arange(n, dtype=np.int64) * 37 + 17) % 251 + bias
            direct = [data[start : start + BLOCK].sum() for start in range(0, n, BLOCK)]
            np.testing.assert_array_equal(expected_sums(n, bias), direct)
            assert np.all(expected_sums(n, 17) - expected_sums(n, 1) > 0)
            cases += 1
    addresses = 0
    for nbytes in SIZES:
        n = nbytes // 4
        assert n % BLOCK == 0 and n <= 2**31 - 1
        for pid in (0, 1, n // BLOCK - 2, n // BLOCK - 1):
            idx = np.int64(pid) * BLOCK + np.arange(BLOCK, dtype=np.int64)
            assert 0 <= int(idx.min()) <= int(idx.max()) < n
            assert int((idx * 4).max()) < nbytes
            addresses += idx.size
        assert int((np.int64(n - 1) * 4)) == nbytes - 4
        cases += 1
    result = dict(
        brief="v1",
        amendment=1,
        status="pass",
        cases=cases,
        boundary_word_addresses=addresses,
        local_gpu_executed=False,
        arithmetic="FMA(2*x+1), FMA(0.5*y-0.5), exact at every step for pattern",
    )
    print(json.dumps(result), flush=True)
    return result


def guard_launch(x, sums, n, pairs, full):
    assert type(n) is int and 0 < n <= 2**30
    assert type(pairs) is int and pairs in (0, 4, 16, 64)
    assert type(full) is bool and full == (n % BLOCK == 0)
    assert x.dtype == torch.float32 and x.ndim == 1 and x.numel() == n
    assert x.stride() == (1,) and x.data_ptr() % 16 == 0
    assert x.storage_offset() == GUARD and x.device == sums.device
    assert x.untyped_storage().nbytes() == (n + 2 * GUARD) * 4
    assert sums.dtype == torch.int32 and sums.ndim == 1
    assert sums.stride() == (1,) and sums.numel() == math.ceil(n / BLOCK)
    assert sums.storage_offset() == 1
    assert sums.untyped_storage().nbytes() == (sums.numel() + 2) * 4
    return dict(
        grid=[math.ceil(n / BLOCK)],
        block=BLOCK,
        warps=WARPS,
        stages=1,
        pairs=pairs,
        mix=bool(pairs),
        full=full,
        input_dtype="torch.float32",
        output_dtype="torch.int32",
        input_elements=n,
        useful_read_bytes=n * 4,
        input_allocation_bytes=x.untyped_storage().nbytes(),
        input_storage_offset_words=GUARD,
        output_storage_offset_words=1,
        cache_modifier=".cg",
        fma_flops_per_useful_byte=pairs,
    )


def check_outputs(pool, bank, n, bias):
    np.testing.assert_array_equal(bank[1:-1].cpu().numpy(), expected_sums(n, bias))
    assert bool((bank[[0, -1]] == SENTINEL).all())
    assert bool(torch.isnan(pool[:GUARD]).all())
    assert bool(torch.isnan(pool[-GUARD:]).all())
    return dict(status="pass", exact=True, per_program_sums=True, guards_intact=True)


def make_graph(pool, n, pairs, calls):
    x = pool[GUARD:-GUARD]
    bank = torch.full(
        (math.ceil(n / BLOCK) + 2,), SENTINEL, dtype=torch.int32, device=x.device
    )
    sums, full = bank[1:-1], n % BLOCK == 0
    audit = guard_launch(x, sums, n, pairs, full)

    def call():
        return read_mix[tuple(audit["grid"])](
            x,
            sums,
            n,
            pairs,
            BLOCK=BLOCK,
            MIX=bool(pairs),
            FULL=full,
            num_warps=WARPS,
            num_stages=1,
        )

    binary = call()
    torch.cuda.synchronize()
    if int(binary.metadata.shared) > 32:
        raise RuntimeError("Unexpected read-kernel LDS use")
    compiler_record(binary, pairs, full)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            call()
    graph.replay()
    torch.cuda.synchronize()
    return dict(graph=graph, bank=bank, audit=audit, binary=binary)


def event_samples(graph, calls, repeats, inner):
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    start = time.time()
    for begin, end in pairs:
        begin.record()
        for _ in range(inner):
            graph.replay()
        end.record()
    torch.cuda.synchronize()
    stop = time.time()
    elapsed_ms = [begin.elapsed_time(end) for begin, end in pairs]
    values = [value * 1000 / (calls * inner) for value in elapsed_ms]
    assert all(math.isfinite(value) and value > 0 for value in values)
    return dict(
        start_epoch_s=start,
        end_epoch_s=stop,
        samples_us=values,
        median_us=statistics.median(values),
        event_ms=sum(elapsed_ms),
        graph_calls=calls,
        inner=inner,
        repeats=repeats,
        total_calls=calls * inner * repeats,
    )


def measure(graph, calls):
    probe = event_samples(graph, calls, 3, 4)
    warm_inner = max(1, math.ceil(1e6 / (probe["median_us"] * calls)))
    event_samples(graph, calls, 1, warm_inner)
    inner = max(1, math.ceil(2e6 / (probe["median_us"] * calls)))
    return event_samples(graph, calls, 6, inner)


def compiler_record(binary, pairs, full, block=BLOCK):
    asm = binary.asm["amdgcn"]
    import re

    private = int(re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", asm)[1])
    fmas = len(re.findall(r"^\s+v_fma_f32\b", asm, re.M))
    assert private == 0 and bool(fmas) == bool(pairs)
    loads = {}
    for opcode in re.findall(r"^\s+((?:global|buffer|flat)_load_b\d+)\b", asm, re.M):
        loads[opcode] = loads.get(opcode, 0) + 1
    if full:
        # Triton 3.9 uses buffer instructions when the pointer range permits it.
        expected = block // (4 * binary.metadata.num_warps * 32)
        assert sum(loads.values()) == expected
        assert set(loads) <= {"global_load_b128", "buffer_load_b128"}
        assert (
            sum(loads.get(name, 0) for name in ("global_load_b128", "buffer_load_b128"))
            == expected
        )
    return dict(
        pairs=pairs,
        full=full,
        private_bytes=private,
        shared_bytes=int(binary.metadata.shared),
        vgpr=int(re.search(r"\.vgpr_count:\s+(\d+)", asm)[1]),
        sgpr=int(re.search(r"\.sgpr_count:\s+(\d+)", asm)[1]),
        static_fma_sites=fmas,
        read_load_opcodes=loads,
        assembly_sha256=hashlib.sha256(asm.encode()).hexdigest(),
        cache_hash=binary.hash,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--power-jsonl", type=Path)
    args = parser.parse_args()
    cpu = validate_cpu()
    if args.cpu_check:
        return
    if args.json is None or args.power_jsonl is None:
        parser.error("--json and --power-jsonl are required for GPU measurements")
    if not torch.cuda.is_available():
        raise RuntimeError("Controller-scheduled GPU required")
    if os.environ.get("TWIN_BUSY") != "0":
        raise RuntimeError("This diagnostic requires gpus: 1x")
    torch.cuda.set_device(0)
    root = Path(__file__).resolve().parents[1]
    result = dict(
        brief="v1",
        amendment=1,
        kind="hbm_read_mix",
        baseline_aiter=BASELINE,
        aiter_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sampler_sha256=hashlib.sha256(
            (root / "ow_bench/power_sample.py").read_bytes()
        ).hexdigest(),
        triton=triton.__version__,
        torch=torch.__version__,
        hip=torch.version.hip,
        hip_visible_devices=os.environ["HIP_VISIBLE_DEVICES"],
        twin_busy=0,
        device=str(torch.cuda.get_device_properties(0)),
        sizes_bytes=list(SIZES),
        variants=VARIANTS,
        tail_lengths=list(TAIL_LENGTHS),
        cpu=cpu,
        correctness=[],
        compiler=[],
        blocks=[],
        idle=[],
        completed=False,
        diagnostic_only=True,
        nomination_allowed=False,
        condition="Imposed identity FMA intensity in the read kernel; exclusive partition",
        limitations=[
            "Throughput includes ALU, issue, loop, reduction, occupancy and read costs",
            "Cap residency is observed, never assumed",
            "This is not a matched serving instruction mix or a hardware ceiling",
            "Socket gross J is not uniquely attributable to the loaded partition",
        ],
    )

    def save():
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    with PowerSampler(args.power_jsonl):
        for n in (*TAIL_LENGTHS, *(size // 4 for size in SIZES)):
            pool = torch.empty(n + 2 * GUARD, dtype=torch.float32, device="cuda")
            pool[:GUARD].fill_(float("nan"))
            pool[-GUARD:].fill_(float("nan"))
            x = pool[GUARD:-GUARD]
            fill_pattern[(math.ceil(n / 4096),)](x, n, 1, TILE=4096, num_warps=4)
            controls = {
                name: make_graph(pool, n, pairs, 8)
                for name, pairs in (("stock", 0), *VARIANTS.items())
            }
            for name, control in controls.items():
                result["compiler"].append(
                    dict(
                        n=n,
                        name=name,
                        **compiler_record(
                            control["binary"], control["audit"]["pairs"], n % BLOCK == 0
                        ),
                    )
                )
                for bias in (1, 17, 1):
                    fill_pattern[(math.ceil(n / 4096),)](
                        x, n, bias, TILE=4096, num_warps=4
                    )
                    control["bank"].fill_(SENTINEL)
                    # Eager call with the same guarded addresses and runtime mix.
                    audit = guard_launch(
                        x,
                        control["bank"][1:-1],
                        n,
                        control["audit"]["pairs"],
                        n % BLOCK == 0,
                    )
                    read_mix[tuple(audit["grid"])](
                        x,
                        control["bank"][1:-1],
                        n,
                        audit["pairs"],
                        BLOCK=BLOCK,
                        MIX=audit["mix"],
                        FULL=audit["full"],
                        num_warps=WARPS,
                        num_stages=1,
                    )
                    eager = check_outputs(pool, control["bank"], n, bias)
                    control["bank"].fill_(SENTINEL)
                    control["graph"].replay()
                    replay = check_outputs(pool, control["bank"], n, bias)
                    result["correctness"].append(
                        dict(
                            n=n,
                            name=name,
                            bias=bias,
                            eager=eager,
                            replay=replay,
                            audit=audit,
                        )
                    )
            save()
            if n * 4 not in SIZES:
                del controls, x, pool
                continue

            def idle(after):
                torch.cuda.synchronize()
                start = time.time()
                time.sleep(8)
                result["idle"].append(
                    dict(
                        nbytes=n * 4,
                        after=after,
                        start_epoch_s=start,
                        end_epoch_s=time.time(),
                    )
                )
                save()

            idle(False)
            for round_id in range(2):
                names = tuple(VARIANTS)
                if round_id:
                    names = names[::-1]
                for name in names:
                    for phase in ("before", "candidate", "after"):
                        selected = name if phase == "candidate" else "stock"
                        control = controls[selected]
                        guard_launch(
                            x, control["bank"][1:-1], n, control["audit"]["pairs"], True
                        )
                        control["bank"].fill_(SENTINEL)
                        timing = measure(control["graph"], 8)
                        gate = check_outputs(pool, control["bank"], n, 1)
                        row = dict(
                            nbytes=n * 4,
                            round=round_id,
                            name=name,
                            phase=phase,
                            selected=selected,
                            pairs=control["audit"]["pairs"],
                            audit=control["audit"],
                            timing=timing,
                            output_gate=gate,
                        )
                        result["blocks"].append(row)
                        save()
                        print(json.dumps(row), flush=True)
            idle(True)
            del controls, x, pool
    assert len(result["correctness"]) == 150
    assert len(result["compiler"]) == 50
    assert len(result["blocks"]) == 48 and len(result["idle"]) == 4
    result["completed"] = True
    save()
    print(
        json.dumps(
            dict(completed=True, diagnostic_only=True, nomination_allowed=False)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
