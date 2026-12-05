#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""gfx1250 gluon gemm_a8w8 (ptpc FP8) sweep for the gpt-oss dense GEMMs: tuned table vs explicit configs incl. SPLIT_K.

opt_weekend REQ_opus_01 (BRIEF v1). Real call: sglang Gfx1250DenseFp8LinearMethod -> gemm_a8w8(x_fp8 [M,K],
w_fp8 [N,K], x_scale fp32 [M,1], w_scale fp32 [N], bias bf16 [N], bf16, backend="gluon").

Timing = one CUDA graph of L calls on L distinct weight copies (like the model's 36 layers: weights cold in L2,
activation hot), replayed R times; us/call = graph time / (R * L). TB/s counts weight bytes only.
Correctness per config = max |y - ref| / max |ref| vs an fp32 torch reference on the same FP8 inputs (gate 1e-2),
checked for every layer after all graph replays (split-K counters must self-reset across replays), and
bitwise/near match vs the tuned-table kernel.

python ow_bench/a8w8_splitk.py [--shapes qkv,o_proj] [--ms 168,44,8] [--full] [--json out.json]
"""
import argparse, itertools, json, math, os, sys, time, traceback

import torch

from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

SHAPES = {  # name: (N, K) per TP2 rank; tp1 = TP1x2 points
    "qkv": (2560, 2880),
    "o_proj": (2880, 2048),
    "qkv_tp1": (5120, 2880),
    "o_proj_tp1": (2880, 4096),
}
FP8 = torch.float8_e4m3fn


def make_inputs(M, N, K, L, dev, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(M, K, generator=g) * 2).to(dev)
    xs = (x.abs().amax(1).clamp_min(1e-10) / 448.0).float()
    xq = (x / xs[:, None]).clamp(-448, 448).to(FP8)
    ws_, wq_, b_ = [], [], []
    for i in range(L):
        w = (torch.randn(N, K, generator=g) * 0.02).to(dev)
        s = (w.abs().amax(1).clamp_min(1e-10) / 448.0).float()
        wq_.append((w / s[:, None]).clamp(-448, 448).to(FP8))
        ws_.append(s.contiguous())
        b_.append((torch.randn(N, generator=g) * 0.1).to(torch.bfloat16).to(dev))
    return xq, xs.reshape(M, 1).contiguous(), wq_, ws_, b_


def reference(xq, xs, wq, ws, b):
    return (xq.float() @ wq.float().T) * xs.reshape(-1, 1) * ws.reshape(1, -1) + b.float()


def run_config(cfg, xq, xs, wq, ws, b, outs, R):
    L = len(wq)

    def step():
        for i in range(L):
            gemm_a8w8(xq, wq[i], xs, ws[i], b[i], torch.bfloat16, y=outs[i], config=cfg, backend="gluon")

    step()  # compile + scratch allocation, outside capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    for o in outs:
        o.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(R):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    us = e0.elapsed_time(e1) * 1e3 / (R * L)
    del g
    return us


def candidates(M, N, K, full):
    """Default: a focused grid (see filters); --full: the whole product within the VGPR / LDS / WG bounds."""
    out = []
    bms = [bm for bm in (16, 32, 64, 128, 256) if bm >= min(M, 16) and (bm <= 2 * M or bm == 16)]
    for bm, bn, bk, nb, nw, sk in itertools.product(bms, (32, 64, 128), (128, 256), (2, 3, 4), (2, 4),
                                                   (1, 2, 3, 4, 6, 8)):
        if bm * bn / (nw * 32) > 128:  # fp32 accumulator VGPRs per lane
            continue
        if nb * (bm + bn) * bk > 256 * 1024:  # LDS ring
            continue
        tiles_k = math.ceil(K / bk)
        per_split = math.ceil(tiles_k / sk)
        if sk > 1 and per_split < 2:
            continue
        wgs = math.ceil(M / bm) * math.ceil(N / bn) * sk
        if not full:
            if wgs < 96 or wgs > 1536:
                continue
            if nb != (2 if per_split <= 2 else 3) and not (nb == 4 and sk == 1):
                continue
            if nw == 2 and bm * bn > 64 * 64 or nw == 4 and bm * bn < 32 * 64:
                continue
            if bk == 128 and sk <= 2 and bm * bn >= 64 * 64:
                continue
            if M >= 128 and bm < 64 or M < 128 and bm > 64:
                continue
        elif wgs < 48 or wgs > 4096:
            continue
        out.append(dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, NUM_BUFFERS=nb, num_warps=nw, waves_per_eu=0, SPLIT_K=sk))
    return out


def tag(c):
    if c is None:
        return "tuned-table"
    return "BM{BLOCK_M}_BN{BLOCK_N}_BK{BLOCK_K}_NB{NUM_BUFFERS}_W{num_warps}_SK{SPLIT_K}".format(**c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="qkv,o_proj")
    ap.add_argument("--ms", default="168,44,8")
    ap.add_argument("--layers", type=int, default=36)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--full", action="store_true", help="whole config product instead of the focused grid")
    ap.add_argument("--max-configs", type=int, default=0, help="cap per (shape, M), 0 = all")
    ap.add_argument("--only", default="", help="comma list of config tags to run (plus tuned-table)")
    ap.add_argument("--json", default="a8w8_splitk.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    print(f"device {torch.cuda.get_device_name()} cus {torch.cuda.get_device_properties(0).multi_processor_count}",
          flush=True)
    results = []
    for shape in args.shapes.split(","):
        N, K = SHAPES[shape]
        for M in [int(m) for m in args.ms.split(",")]:
            L = args.layers
            xq, xs, wq, ws, b = make_inputs(M, N, K, L, dev)
            refs = [reference(xq, xs, wq[i], ws[i], b[i]) for i in range(L)]
            outs = [torch.empty(M, N, dtype=torch.bfloat16, device=dev) for _ in range(L)]
            cands = candidates(M, N, K, args.full)
            if args.only:
                keep = set(args.only.split(","))
                cands = [c for c in cands if tag(c) in keep]
            if args.max_configs:
                cands = cands[: args.max_configs]
            wbytes = N * K
            base_out = None
            rows = []
            t0 = time.time()
            for cfg in [None] + cands:
                r = dict(shape=shape, M=M, N=N, K=K, cfg=tag(cfg), config=cfg)
                try:
                    us = run_config(cfg, xq, xs, wq, ws, b, outs, args.reps)
                    err = max(((o.float() - rf).abs().max() / rf.abs().max()).item() for o, rf in zip(outs, refs))
                    nan = any(torch.isnan(o).any().item() for o in outs)
                    if cfg is None:
                        base_out = [o.clone() for o in outs]
                        dbase = 0.0
                    else:
                        dbase = max(((o.float() - bo.float()).abs().max() / bo.float().abs().max()).item()
                                    for o, bo in zip(outs, base_out))
                    ok = (not nan) and err <= 1e-2
                    r.update(us=us, tbps=wbytes / us / 1e6, err=err, d_vs_table=dbase, ok=ok)
                    print(f"{shape:8s} M{M:4d} {tag(cfg):34s} {us:7.2f} us {wbytes / us / 1e6:5.2f} TB/s "
                          f"err {err:.2e} d_tbl {dbase:.2e} {'OK' if ok else 'FAIL'}", flush=True)
                except Exception as e:  # noqa: BLE001
                    r.update(us=None, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
                    print(f"{shape:8s} M{M:4d} {tag(cfg):34s} ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)
                    if cfg is None:
                        traceback.print_exc()
                        break
                rows.append(r)
            results += rows
            good = sorted([r for r in rows if r.get("ok")], key=lambda r: r["us"])
            base = next((r for r in rows if r["cfg"] == "tuned-table"), None)
            print(f"\n## {shape} M={M} N={N} K={K}: {len(rows)} configs in {time.time() - t0:.0f}s; "
                  f"tuned-table {base and base.get('us') and round(base['us'], 2)} us")
            print("| rank | config | us | TB/s | err | vs table |\n|---:|---|---:|---:|---:|---:|")
            for i, r in enumerate(good[:12]):
                sp = f"{base['us'] / r['us']:.2f}x" if base and base.get("us") else ""
                print(f"| {i + 1} | {r['cfg']} | {r['us']:.2f} | {r['tbps']:.2f} | {r['err']:.1e} | {sp} |")
            print(flush=True)
            with open(args.json, "w") as f:
                json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
