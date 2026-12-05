#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Energy of the gfx1250 Lamport AR (+RMSNorm) waits under rank skew, vs the poll back-off
AITER_LAMPORT_POLL_SLEEP (read once per process at init). opt_weekend ow_opus, BRIEF v1 Amendment 1.

TP2 on one card (both partitions). Per rank, a CUDA graph of CALLS x [skew delay on rank 0 only
(torch.cuda._sleep(cycles): a clock-polling wait of ~the given cycles) -> AR], where AR is the gpt-oss decode
shape (M rows x 2880 bf16): `fused` = lamport_fused_ar_rms_quant (AR + residual + RMSNorm + per-token FP8, the B2a
kernel), `ar` = the plain one-shot all-reduce today's model uses (lamport_all_reduce -> lamport_ar_1shot). The graph is
replayed for --secs while rank 0 samples `amd-smi metric -g <gpu> -p -c` (socket = the card = both ranks).
Prints per (mode, skew): us per call (slowest rank), socket W, GFX MHz, energy per call = W * us [uJ].
Correctness: fused output vs the barrier fused kernel (car_fused) bit for bit, on the first call.

for s in 0 1 2 4 8; do AITER_LAMPORT_POLL_SLEEP=$s python ow_bench/lamport_poll_energy.py; done
"""
import argparse, json, os, statistics, subprocess, threading, time
from multiprocessing import Pool, set_start_method

import torch
import torch.distributed as dist

EPS = 1e-6
N = 2880


def sampler(gpu, out, stop):
    while not stop.is_set():
        try:
            d = json.loads(subprocess.run(["amd-smi", "metric", "-g", str(gpu), "-p", "-c", "--json"],
                                          capture_output=True, text=True, timeout=10).stdout)
            g = d["gpu_data"][0] if isinstance(d, dict) else d[0]
            out.append((time.time(), float(g["power"]["socket_power"]["value"]),
                        float(g["clock"]["gfx_0"]["clk"]["value"])))
        except Exception:  # noqa: BLE001
            time.sleep(0.5)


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
    dist.all_reduce(torch.zeros(1, device="cuda"), group=group)
    g = torch.Generator(device="cuda").manual_seed(1 + rank)
    x = torch.randn(args.m, N, device="cuda", generator=g).to(torch.bfloat16)
    res = torch.randn(args.m, N, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7)).to(
        torch.bfloat16)
    w = torch.randn(N, device="cuda", generator=torch.Generator(device="cuda").manual_seed(8)).to(torch.bfloat16)
    rows = []
    assert ca.should_lamport_ar_rms(x, res, w, N), "Lamport AR+RMS does not take hidden 2880 (need lamport-rms-pad)"
    assert ca.should_lamport_ar(x), "Lamport one-shot AR does not take this size"
    got = ca.lamport_fused_ar_rms_quant(x, res, w, EPS)
    want = ca.custom_fused_ar_rms_quant(x, res, w, EPS, use_1stage=True)
    exact = all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(got, want))

    samples, stop = [], threading.Event()
    if rank == 0:
        threading.Thread(target=sampler, args=(smi_gpu, samples, stop), daemon=True).start()
        time.sleep(3)
    for mode in args.modes.split(","):
        for skew in [int(s) for s in args.skews.split(",")]:
            def step():
                for _ in range(args.calls):
                    if rank == 0 and skew > 0:
                        torch.cuda._sleep(skew)
                    if mode == "fused":
                        ca.lamport_fused_ar_rms_quant(x, res, w, EPS)
                    else:
                        ca.lamport_all_reduce(x)  # lamport_ar_1shot_gfx1250, today's in-layer AR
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
            graph.reset()
            if rank == 0:
                s = [(p, c) for t, p, c in samples if t0 + 0.5 <= t <= t1]
                wsock = statistics.fmean(p for p, _ in s) if s else float("nan")
                mhz = statistics.median(c for _, c in s) if s else float("nan")
                rows.append(dict(mode=mode, skew_cycles=skew, us=us, W=wsock, MHz=mhz, samples=len(s)))
            else:
                rows.append(dict(mode=mode, skew_cycles=skew, us=us))
            time.sleep(1)
    stop.set()
    torch.cuda.synchronize()
    get_tp_group().barrier()
    destroy_model_parallel()
    destroy_distributed_environment()
    return rows, exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=168)
    ap.add_argument("--calls", type=int, default=72)
    ap.add_argument("--skews", default="0,4000,10000,20000", help="rank-0 delay cycles before each AR")
    ap.add_argument("--modes", default="fused,ar")
    ap.add_argument("--secs", type=float, default=6.0)
    args = ap.parse_args()
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
    vis = os.environ.get("HIP_VISIBLE_DEVICES", "0,1").split(",")
    smi_gpu = os.environ.get("AMDSMI_GPU", vis[0])
    set_start_method("spawn", force=True)
    init = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(2) as pool:
        jobs = [pool.apply_async(worker, (r, 2, init, args, smi_gpu)) for r in range(2)]
        res = [j.get(timeout=1800) for j in jobs]
    sleep = os.environ.get("AITER_LAMPORT_POLL_SLEEP", "0")
    print(f"\nAITER_LAMPORT_POLL_SLEEP={sleep}  m={args.m}  fused bit-exact vs barrier kernel: "
          f"{res[0][1] and res[1][1]}")
    print("| poll_sleep | mode | skew cycles | us/call (slowest rank) | socket W | GFX MHz | uJ/call | samples |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for r0, r1 in zip(res[0][0], res[1][0]):
        us = max(r0["us"], r1["us"])
        print(f"| {sleep} | {r0['mode']} | {r0['skew_cycles']} | {us:.2f} | {r0['W']:.0f} | {r0['MHz']:.0f} | "
              f"{r0['W'] * us:.0f} | {r0['samples']} |", flush=True)


if __name__ == "__main__":
    main()
