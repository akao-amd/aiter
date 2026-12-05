# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1; controller lane v2.1 (gpus: 1x); ow_opus TASK_21
"""Gross-energy screen of AITER_GPT_OSS_MOE_GENERAL at the non-primary gpt-oss decode points.

Full-MoE calls (FC1 + FC2 with scatter/gammas) of the served shapes, CUDA-graph replays over a pool of weight banks,
recovered A1/B/A2 phases (A = B11zk stock), timestamped amd-smi samples. Row format = codexB's fc*_energy benches, so
codexB/scripts/summarize_fc1_energy.py's phase_summary/power_samples read it (opus/scripts/summarize_moe_general_energy.py
adds the point/arm columns). Every arm must be bitwise equal to stock and engage exactly its features before timing.
"""

import argparse
import importlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

POINTS = {  # graph bs, intermediate per partition
    "tp2-128k": (48, 1440),
    "tp1x2-32k": (88, 2880),
    "tp1x2-128k": (24, 2880),
    "tp1-c168": (168, 2880),
}
# "stock" = stock-as-B control (B launches the same kernels as A): measures middle-arm noise.
TIMED_ARMS = ["stock", "fc1_tiles", "fc1_zero", "fc2_tiles", "fc2_wk", "all"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--points", nargs="+", default=["tp2-128k", "tp1x2-32k", "tp1x2-128k"], choices=list(POINTS))
    ap.add_argument("--arms", nargs="+", default=TIMED_ARMS[1:], choices=TIMED_ARMS)
    ap.add_argument("--patterns", nargs="+", default=["random", "skewed"])
    ap.add_argument("--check-patterns", nargs="+", default=["random", "skewed", "concentrated", "tied"])
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--calls", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--power-output", type=Path)
    ap.add_argument("--describe", action="store_true")
    a = ap.parse_args()
    if min(a.pool, a.calls, a.rounds) < 1 or a.calls % a.pool:
        ap.error("pool/calls/rounds positive, calls a multiple of pool")
    if not math.isfinite(a.seconds) or not 3 <= a.seconds <= 30:
        ap.error("phase seconds in [3, 30]")
    if any(p not in a.check_patterns for p in a.patterns):
        ap.error("timed patterns must also be checked")
    return a


def arms_for(point, arms):
    # TP2 FC2 has no tile override: fc2_tiles == stock there.
    return [x for x in arms if not (x == "fc2_tiles" and POINTS[point][1] == 1440)
            and not (x != "stock" and point in T_NOT_GENERALISED)]


T_NOT_GENERALISED = {"tp1x2-128k"}  # mirrors test_moe_a8w4_general.NOT_GENERALISED (r2)


def work_proxy(hist, point, arm, ARMS, dims):
    """Logical weight bytes per full-MoE call (one pass per active expert; not HBM counters)."""
    batch, inter = POINTS[point]
    inter_g, _ = dims(inter)
    g1, g2, d1, d2 = ARMS[arm]
    active = sum(c > 0 for c in hist)
    n1 = 2 * inter_g - (128 if (g1 and d1) else 0)
    k2 = inter if (g2 and d2) else inter_g
    return dict(active_experts=active, fc1_weight_bytes=active * n1 * 2944 // 2,
                fc2_weight_bytes=active * 2880 * k2 // 2, routed_rows=4 * batch)


def main():
    a = parse_args()
    plan = [(pt, pat, arm) for pt in a.points for pat in a.patterns for arm in arms_for(pt, a.arms)]
    if a.describe:
        print(json.dumps(dict(brief="v1 + Amendment 1", points={p: POINTS[p] for p in a.points}, arms=a.arms,
                              timed_triples=len(plan) * a.rounds, phase_seconds=a.seconds,
                              est_minutes=round(len(plan) * a.rounds * 3 * (a.seconds + 1.5) / 60, 1))))
        return
    if a.output.exists():
        raise FileExistsError("keep previous evidence; use a new output path")

    import torch
    import triton

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ow_bench.power_sample import PowerSampler
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from op_tests.triton_tests.moe import test_moe_a8w4_general as T
    from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import assert_exact, make_inputs

    assert get_arch() == "gfx1250"
    routing_mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    routing_mod.is_tdm_avail = lambda: False
    mod = importlib.import_module("aiter.ops.triton.moe.moe_op_gemm_a8w4")
    # serving values of the B11zk flags (read at import; set explicitly so the bench does not depend on env)
    mod._32K_MOE_UP_ROW_TILES = True
    mod._GPT_OSS_SPARSE_FC1_WMMA = True
    mod._GPT_OSS_SPARSE_FC1_EPILOGUE = True
    kernel = mod._moe_gemm_a8w4_decode_gluon
    a.output.parent.mkdir(parents=True, exist_ok=True)

    def save(rec):
        with a.output.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    class Patch:
        """Set the module flags of one arm and audit its launches (no nesting: always wraps `kernel`)."""

        def __init__(self, arm):
            self.arm = arm

        def __enter__(self):
            g1, g2, _, _ = T.ARMS[self.arm]
            self.prev = (mod._MOE_GENERAL_FC1, mod._MOE_GENERAL_FC2, mod._moe_gemm_a8w4_decode_gluon)
            mod._MOE_GENERAL_FC1, mod._MOE_GENERAL_FC2 = g1, g2
            self.audit = T.Audit(kernel)
            mod._moe_gemm_a8w4_decode_gluon = self.audit
            return self.audit

        def __exit__(self, *exc):
            mod._MOE_GENERAL_FC1, mod._MOE_GENERAL_FC2, mod._moe_gemm_a8w4_decode_gluon = self.prev

    banks = {}
    for inter in sorted({POINTS[p][1] for p in a.points}):
        banks[inter] = [T.make_weights(71 + bank, inter) for bank in range(a.pool)]
        torch.cuda.synchronize()

    def call(point, arm, case, bank):
        _, inter = POINTS[point]
        _, _, d1, d2 = T.ARMS[arm]
        w = banks[inter][bank]
        from op_tests.triton_tests.moe.test_moe_a8w4_up_row_tiles import down, up

        mid = up(lambda *x, **k: mod.moe_gemm_a8w4(*x, zero_padded_N=2 * inter if d1 else None, **k), case, w)
        return mid, down(lambda *x, **k: mod.moe_gemm_a8w4(*x, zero_padded_K=inter if d2 else None, **k),
                         mid, case, w, True)

    # ---- correctness + engagement (all check patterns, all banks) before any timing
    cases, stock, hists = {}, {}, {}
    for pt in a.points:
        batch, inter = POINTS[pt]
        for pat in a.check_patterns:
            case = make_inputs(batch, pat)
            cases[pt, pat] = case
            hists[pt, pat] = case[2].expt_hist.tolist()
            with Patch("stock"):
                stock[pt, pat] = [call(pt, "stock", case, b) for b in range(a.pool)]
        for arm in arms_for(pt, a.arms):
            assert T.NOT_GENERALISED == T_NOT_GENERALISED
            want1, want2 = T.expected_features(pt, arm)
            with Patch(arm) as audit:
                for pat in a.check_patterns:
                    for b in range(a.pool):
                        mid, out = call(pt, arm, cases[pt, pat], b)
                        assert_exact(mid, stock[pt, pat][b][0])
                        assert_exact(out, stock[pt, pat][b][1])
            seen = audit.distinct()
            fc1 = [r for r in seen if r["role"] == "fc1"]
            fc2 = [r for r in seen if r["role"] == "fc2"]
            assert len(fc1) == 1 and len(fc2) == 1, seen
            assert {k: fc1[0][k] for k in want1} == want1, (pt, arm, fc1, want1)
            assert {k: fc2[0][k] for k in want2} == want2, (pt, arm, fc2, want2)
            save(dict(brief="v1 + Amendment 1", kind="correctness", status="pass", point=pt, arm=arm,
                      patterns=a.check_patterns, banks=a.pool, exact_vs_stock=True, launches=seen))

    # ---- energy phases
    def capture(pt, arm, pat):
        case = cases[pt, pat]
        for b in range(a.pool):
            call(pt, arm, case, b)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [call(pt, arm, case, i % a.pool) for i in range(a.calls)]
        for mid, out in outs:
            mid.view(torch.uint8).fill_(0x7F)
            out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        for i, (mid, out) in enumerate(outs):
            assert_exact(mid, stock[pt, pat][i % a.pool][0])
            assert_exact(out, stock[pt, pat][i % a.pool][1])
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        return graph, outs

    def measure(pt, arm, pat, phase):
        with Patch(arm) as audit:
            graph, outs = capture(pt, arm, pat)
            start_epoch = time.time()
            begin = time.monotonic()
            save(dict(brief="v1 + Amendment 1", kind="phase_start", phase=phase, epoch_s=start_epoch))
            samples, batches, gpu_ms = [], 0, 0.0
            while time.monotonic() - begin < a.seconds:
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(8):
                    graph.replay()
                e.record()
                e.synchronize()  # bound queued work so the wall phase matches the power window
                el = s.elapsed_time(e)
                gpu_ms += el
                batches += 1
                samples.append(el * 1000 / (a.calls * 8))
            end_epoch = time.time()
            save(dict(brief="v1 + Amendment 1", kind="phase_end", phase=phase, epoch_s=end_epoch))
            for i, (mid, out) in enumerate(outs):
                assert_exact(mid, stock[pt, pat][i % a.pool][0])
                assert_exact(out, stock[pt, pat][i % a.pool][1])
            graph.reset()
            return dict(median_us=statistics.median(samples), samples_us=samples, start_epoch_s=start_epoch,
                        end_epoch_s=end_epoch, gpu_ms=gpu_ms, calls=batches * 8 * a.calls,
                        launches=audit.distinct())

    rng = random.Random(1205)
    power_output = a.power_output or a.output.with_suffix(".power.jsonl")
    with PowerSampler(power_output):
        for rnd in range(a.rounds):
            rng.shuffle(plan)
            for pt, pat, arm in plan:
                name = f"r{rnd}_{pt}_{pat}_{arm}"
                before = measure(pt, "stock", pat, name + "_A1")
                result = measure(pt, arm, pat, name + "_B")
                after = measure(pt, "stock", pat, name + "_A2")
                save(dict(brief="v1 + Amendment 1", kind="energy_timing", status="pass", point=pt, arm=arm,
                          batch=POINTS[pt][0], intermediate=POINTS[pt][1], round=rnd, pattern=pat,
                          candidate=dict(arm=arm, point=pt),
                          work_proxy=work_proxy(hists[pt, pat], pt, arm, T.ARMS, T.dims),
                          baseline_work_proxy=work_proxy(hists[pt, pat], pt, "stock", T.ARMS, T.dims),
                          pool=a.pool, a_before=before, b_fused=result, a_after=after,
                          torch=torch.__version__, triton=triton.__version__,
                          note="gross card J incl. idle twin; join power samples by epoch"))


if __name__ == "__main__":
    main()
