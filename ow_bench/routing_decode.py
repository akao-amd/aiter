# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1
"""A/B/A timing and exact checks for the opt-in public decode routing path."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.moe_routing.test_routing_decode import (
    assert_exact,
    make_logits,
    tensors,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[44, 168, 256])
    parser.add_argument(
        "--patterns", nargs="+", default=["random", "concentrated", "skewed"]
    )
    parser.add_argument("--warps", nargs="+", type=int, default=[2, 4, 8])
    args = parser.parse_args()
    if get_arch() != "gfx1250":
        raise RuntimeError("Decode routing requires gfx1250")
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    mod.is_tdm_avail = lambda: False
    stock_dispatch = mod.get_moe_dispatch
    failures = 0

    def bench(logits):
        mod.routing(logits, 4, sm_first=False)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        outputs = []
        with torch.cuda.graph(graph):
            for _ in range(100):
                outputs.append(mod.routing(logits, 4, sm_first=False))
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        measurements = []
        for _ in range(7):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            measurements.append(start.elapsed_time(end) * 10)
        return dict(
            median_us=sorted(measurements)[len(measurements) // 2],
            samples_us=measurements,
        )

    for batch in args.batches:
        for pattern in args.patterns:
            logits = make_logits(batch, pattern)
            mod._GPT_OSS_FUSED_ROUTING = False
            stock = mod.routing(logits, 4, sm_first=False)
            before = bench(logits)
            for warps in args.warps:

                def dispatch(*pos):
                    value = stock_dispatch(*pos)
                    if pos[0] == "MOE-ROUTING-DECODE":
                        return {"sort": dict(value["sort"], num_warps=warps)}
                    return value

                record = dict(
                    brief="v1",
                    batch=batch,
                    pattern=pattern,
                    warps=warps,
                    a_before_us=before["median_us"],
                    a_before_samples_us=before["samples_us"],
                )
                try:
                    with patch.object(mod, "get_moe_dispatch", dispatch):
                        mod._GPT_OSS_FUSED_ROUTING = True
                        candidate = mod.routing(logits, 4, sm_first=False)
                        assert_exact(candidate, stock)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            replay = mod.routing(logits, 4, sm_first=False)
                        for value in tensors(replay):
                            value.fill_(
                                float("nan") if value.is_floating_point() else 0x5A5A
                            )
                        graph.replay()
                        torch.cuda.synchronize()
                        assert_exact(replay, stock)
                        candidate_timing = bench(logits)
                        record.update(
                            status="pass",
                            b_us=candidate_timing["median_us"],
                            b_samples_us=candidate_timing["samples_us"],
                        )
                except Exception as error:
                    record.update(status="fail", error=str(error)[:3000])
                    failures += 1
                mod._GPT_OSS_FUSED_ROUTING = False
                after = bench(logits)
                record["a_after_us"] = after["median_us"]
                record["a_after_samples_us"] = after["samples_us"]
                print(json.dumps(record), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
