#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Energy of the gfx1250 Lamport one-shot AR and fused AR+RMSNorm waits under rank skew, vs the poll back-off
AITER_LAMPORT_POLL_SLEEP (read once per process at init). opt_weekend ow_opus, BRIEF v1 Amendment 1. r1 adds the
correctness gates and sampler controls of codexB's review (REVIEW_lamport-poll-backoff_by_codexB.md).

TP2 on one card (both partitions). Per rank, a CUDA graph of CALLS x [rank-0 skew (torch.cuda._sleep(cycles), a
clock-polling wait; its cost is part of the measured work) -> AR] at the gpt-oss decode shape (M x 2880 bf16):
  fused = lamport_fused_ar_rms_quant (AR + residual + RMSNorm + per-token FP8: the B2a kernel)
  ar    = lamport_all_reduce (lamport_ar_1shot_gfx1250: today's in-layer AR)
Correctness (fails the run, on both ranks, before any timing is published):
  - eager: fused == barrier kernel custom_fused_ar_rms_quant (bit for bit, all outputs); ar == rank-ordered fp32
    sum rounded once to bf16 (bit for bit)
  - graph: after the timing phase, for each input of a 2-input bank: copy into the captured input, poison the
    captured outputs (NaN / 0xFF), replay once, compare the last call's outputs with that input's reference
  - every check is agreed across ranks (all_reduce MIN) before the next replay loop
Power: rank 0 samples `amd-smi metric -g <gpu> -p -c --json` at a fixed ~1 Hz cadence (start/end timestamps kept,
missing/non-finite samples dropped; a window with < 3 samples reports n/a). Metric = gross card energy per call
(amortized): socket W x us/call, where us/call = measured window / calls (includes the skew kernel and the
host-side stop agreement every 10 replays). Ranks synthetic conditions; serving value is decided by e2e A/B/A.

for s in 0 1 2 4 8 0; do AITER_LAMPORT_POLL_SLEEP=$s python ow_bench/lamport_poll_energy.py; done   # 0 again = drift control
"""
import argparse, json, math, os, statistics, subprocess, threading, time
from multiprocessing import Pool, set_start_method

import torch
import torch.distributed as dist

EPS = 1e-6
N = 2880


def sampler(gpu, out, stop, period=1.0):
    nxt = time.time()
    while not stop.is_set():
        t_start = time.time()
        try:
            d = json.loads(subprocess.run(["amd-smi", "metric", "-g", str(gpu), "-p", "-c", "--json"],
                                          capture_output=True, text=True, timeout=10).stdout)
            g = d["gpu_data"][0] if isinstance(d, dict) else d[0]
            p = float(g["power"]["socket_power"]["value"])
            c = float(g["clock"]["gfx_0"]["clk"]["value"])
            if math.isfinite(p) and math.isfinite(c):
                out.append((t_start, time.time(), p, c))
        except Exception:  # noqa: BLE001
            pass
        nxt += period
        time.sleep(max(0.0, nxt - time.time()))


def window(samples, t0, t1):
    s = [(p, c) for ts, te, p, c in samples if ts >= t0 and te <= t1]
    if len(s) < 3:
        return float("nan"), float("nan"), len(s)
    return statistics.fmean(p for p, _ in s), statistics.median(c for _, c in s), len(s)


def bits_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def inputs(seed, rank, m):
    g = torch.Generator(device="cuda").manual_seed(seed * 100 + rank)
    return torch.randn(m, N, device="cuda", generator=g).to(torch.bfloat16)


def ar_reference(seed, tp, m):
    acc = None
    for r in range(tp):  # rank order, fp32, rounded once
        v = inputs(seed, r, m).float()
        acc = v if acc is None else acc + v
    return acc.to(torch.bfloat16)


def worker(rank, tp, init_method, args, smi_gpu):
    from aiter.dist.parallel_state import (destroy_distributed_environment, destroy_model_parallel,
                                           ensure_model_parallel_initialized, get_tp_group, graph_capture,
                                           init_distributed_environment, set_custom_all_reduce)
    torch.cuda.set_device(rank)
    set_custom_all_reduce(True)
    init_distributed_environment(world_size=tp, rank=rank, distributed_init_method=init_method)
    ensure_model_parallel_initialized(tp, 1)
    ca = get_tp_group().device_communicator.ca_comm
    group = get_tp_group().device_group

    def agree(ok, what):
        f = torch.tensor([1 if ok else 0], device="cuda")
        dist.all_reduce(f, op=dist.ReduceOp.MIN, group=group)
        if f.item() == 0:
            raise RuntimeError(f"rank {rank}: correctness gate failed: {what} (local ok={ok})")

    dist.all_reduce(torch.zeros(1, device="cuda"), group=group)
    res = torch.randn(args.m, N, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7)).to(
        torch.bfloat16)
    w = torch.randn(N, device="cuda", generator=torch.Generator(device="cuda").manual_seed(8)).to(torch.bfloat16)
    bank = [inputs(s, rank, args.m) for s in (1, 2)]
    x = bank[0].clone()  # the captured input buffer
    assert ca.should_lamport_ar_rms(x, res, w, N), "Lamport AR+RMS does not take hidden 2880 (need lamport-rms-pad)"
    assert ca.should_lamport_ar(x), "Lamport one-shot AR does not take this size"

    refs = {}
    for k, xb in enumerate(bank):
        want = ca.custom_fused_ar_rms_quant(xb, res, w, EPS, use_1stage=True)
        got = ca.lamport_fused_ar_rms_quant(xb, res, w, EPS)
        ok_f = len(got) == len(want) and all(bits_equal(a, b) for a, b in zip(got, want))
        ar_want = ar_reference(k + 1, tp, args.m)
        ok_a = bits_equal(ca.lamport_all_reduce(xb), ar_want)
        agree(ok_f, f"eager fused vs barrier kernel, input {k}")
        agree(ok_a, f"eager one-shot AR vs rank-ordered fp32 sum, input {k}")
        refs[("fused", k)] = [t.clone() for t in want]
        refs[("ar", k)] = [ar_want]

    samples, stop = [], threading.Event()
    if rank == 0:
        threading.Thread(target=sampler, args=(smi_gpu, samples, stop), daemon=True).start()
        time.sleep(4)
    rows = []
    for mode in args.modes.split(","):
        for skew in [int(s) for s in args.skews.split(",")]:
            last = {}

            def step():
                for _ in range(args.calls):
                    if rank == 0 and skew > 0:
                        torch.cuda._sleep(skew)
                    if mode == "fused":
                        last["out"] = list(ca.lamport_fused_ar_rms_quant(x, res, w, EPS))
                    else:
                        last["out"] = [ca.lamport_all_reduce(x)]
            x.copy_(bank[0])
            graph = torch.cuda.CUDAGraph()
            with graph_capture() as gc:
                step()
                with torch.cuda.graph(graph, stream=gc.stream):
                    step()
            torch.cuda.synchronize()
            get_tp_group().barrier()
            for _ in range(20):
                graph.replay()
            torch.cuda.synchronize()
            get_tp_group().barrier()
            t0 = time.time()
            n = 0
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            while True:
                for _ in range(10):
                    graph.replay()
                n += 10
                torch.cuda.synchronize()
                flag = torch.tensor([1 if time.time() - t0 < args.secs else 0], device="cuda")
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)  # both ranks stop together
                if flag.item() == 0:
                    break
            e1.record()
            torch.cuda.synchronize()
            t1 = time.time()
            us = e0.elapsed_time(e1) * 1e3 / (n * args.calls)
            # graph gate: per bank input, poison the captured outputs, replay once, compare
            for k, xb in enumerate(bank):
                x.copy_(xb)
                for t in last["out"]:
                    t.view(torch.uint8).fill_(0xFF)
                torch.cuda.synchronize()
                get_tp_group().barrier()
                graph.replay()
                torch.cuda.synchronize()
                ok = all(bits_equal(a, b) for a, b in zip(last["out"], refs[(mode, k)]))
                agree(ok, f"graph replay {mode} skew {skew} input {k} after {n} replays")
            graph.reset()
            wsock, mhz, ns = window(samples, t0 + 0.5, t1) if rank == 0 else (float("nan"),) * 2 + (0,)
            rows.append(dict(mode=mode, skew_cycles=skew, us=us, W=wsock, MHz=mhz, samples=ns, replays=n))
            time.sleep(1.5)
    stop.set()
    raw = list(samples)
    torch.cuda.synchronize()
    get_tp_group().barrier()
    destroy_model_parallel()
    destroy_distributed_environment()
    return rows, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=168)
    ap.add_argument("--calls", type=int, default=72)
    ap.add_argument("--skews", default="0,4000,10000,20000", help="rank-0 torch.cuda._sleep cycles before each AR")
    ap.add_argument("--modes", default="fused,ar")
    ap.add_argument("--secs", type=float, default=8.0)
    ap.add_argument("--raw", default="", help="write rank-0 raw power samples (json) here")
    args = ap.parse_args()
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
    vis = os.environ.get("HIP_VISIBLE_DEVICES", "0,1").split(",")
    smi_gpu = os.environ.get("AMDSMI_GPU", vis[0])
    set_start_method("spawn", force=True)
    init = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(2) as pool:
        jobs = [pool.apply_async(worker, (r, 2, init, args, smi_gpu)) for r in range(2)]
        res = [j.get(timeout=1800) for j in jobs]  # a failed gate raises here
    sleep = os.environ.get("AITER_LAMPORT_POLL_SLEEP", "0")
    if args.raw:
        with open(args.raw, "w") as f:
            json.dump(dict(poll_sleep=sleep, samples=res[0][1], rows=res[0][0]), f)
    print(f"\nAITER_LAMPORT_POLL_SLEEP={sleep}  m={args.m}  calls/graph={args.calls}  all correctness gates PASSED "
          f"(eager fused + AR bit-exact; graph replays with poisoned outputs and a 2-input bank)")
    print("| poll_sleep | mode | skew cycles | us/call amortized (slowest rank) | socket W | GFX MHz | "
          "gross uJ/call | samples | replays |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for r0, r1 in zip(res[0][0], res[1][0]):
        us = max(r0["us"], r1["us"])
        uj = f"{r0['W'] * us:.0f}" if math.isfinite(r0["W"]) else "n/a"
        wtxt = f"{r0['W']:.0f}" if math.isfinite(r0["W"]) else "n/a"
        mtxt = f"{r0['MHz']:.0f}" if math.isfinite(r0["MHz"]) else "n/a"
        print(f"| {sleep} | {r0['mode']} | {r0['skew_cycles']} | {us:.2f} | {wtxt} | {mtxt} | {uj} | "
              f"{r0['samples']} | {r0['replays']} |", flush=True)


if __name__ == "__main__":
    main()
