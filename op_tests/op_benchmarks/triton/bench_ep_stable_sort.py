# SPDX-License-Identifier: MIT
"""BRIEF v1 + Amendment1: public EP sorter timing; gross J is measured separately."""

import argparse
import importlib
from unittest.mock import patch

import torch
import triton
from aiter import logger


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    logits = torch.randn((168, 128), device=args.device, dtype=torch.float32)
    vals, ids = torch.topk(logits, 4, dim=-1)
    weights = torch.softmax(vals, dim=-1)
    ids = ids.int()
    expert_map = torch.full((129,), -1, device=args.device, dtype=torch.int32)
    expert_map[:64] = torch.arange(64, device=args.device, dtype=torch.int32)
    count = torch.tensor([168], device=args.device, dtype=torch.int32)
    bufs = route._compute_expt_data_internal(64, 672, 16, ids.device)

    def run():
        return route.ep_sort_routing(
            weights, ids, expert_map, 64, count, 168, 4, 672, bufs
        )

    for enabled in (False, True):
        with patch.object(route, "_GPT_OSS_EP_STABLE_SORT", enabled):
            ms = triton.testing.do_bench_cudagraph(run)
            logger.info("EP stable sort enabled=%s us=%s", enabled, ms * 1000)


if __name__ == "__main__":
    main()
