# SPDX-License-Identifier: MIT
"""BRIEF v1 + Amendment1: public EP key sorter with a rotating input pool."""

import argparse
import importlib
from unittest.mock import patch

from aiter import logger
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.moe.moe_routing.test_ep_key_sort_live_bins import (
    make_ep_sort_inputs,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    bench = RotatingBufferBench()
    bench.build_pool(
        [lambda: make_ep_sort_inputs(device=args.device)],
        [("weights", "ids", "expert_map", "count", "bufs")],
    )

    def run(weights, ids, expert_map, count, bufs):
        return route.ep_sort_routing(
            weights, ids, expert_map, 64, count, 168, 4, 672, bufs
        )

    for enabled in (False, True):
        with patch.object(route, "_GPT_OSS_EP_KEY_SORT_LIVE_BINS", enabled):
            milliseconds = bench.bench(run)
            logger.info("EP key sort enabled=%s us=%s", enabled, milliseconds * 1000)


if __name__ == "__main__":
    main()
