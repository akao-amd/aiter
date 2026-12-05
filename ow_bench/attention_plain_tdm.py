"""BRIEF.md v1: probe existing Gluon TDM decode over plain NHD FP8 caches.

The public attention wrapper is steered only in this benchmark process.
K/V storage spans >=3GiB per tensor, with live pages on both sides of 2GiB.
Production dispatch and kernel code are unchanged.
"""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ow_bench import attention_decode_sweep as bench


def candidates(_preset):
    rows = [{"name": "baseline", "producer": "default"}]
    for segments in (4, 2, 8, 16, 1):
        rows.append(
            {
                "name": f"plain-tdm-s{segments}",
                "producer": "gluon3d",
                "segments": segments,
            }
        )
    for warps in (2, 4):
        rows.append(
            {
                "name": f"plain-tdm-s4-nw{warps}",
                "producer": "gluon3d",
                "segments": 4,
                "warps": warps,
            }
        )
    for waves in (2, 4):
        rows.append(
            {
                "name": f"plain-tdm-s4-we{waves}",
                "producer": "gluon3d",
                "segments": 4,
                "waves": waves,
            }
        )
    rows.append(
        {
            "name": "plain-tdm-s4-bm32-nw2",
            "producer": "gluon3d",
            "segments": 4,
            "warps": 2,
            "block_m": 32,
        }
    )
    rows.append({"name": "baseline-after", "producer": "default"})
    return rows


def target(params):
    return (
        params.all_decode
        and not params.shuffled_kv_cache
        and params.num_query_heads == 32
        and params.num_kv_heads == 4
        and params.head_size == params.head_size_v == params.block_size == 64
        and params.q_dtype == params.kv_cache_dtype == params.v_cache_dtype
        and params.q_dtype.itemsize == 1
    )


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--kv-storage-gib", type=float, default=3)
    args, remaining = parser.parse_known_args()
    if args.kv_storage_gib <= 2:
        parser.error("--kv-storage-gib must exceed 2 for the serving allocation probe")
    sys.argv = [sys.argv[0], *remaining]
    make_case = bench.make_case
    stock_steer = bench.steer

    def large_case(*pos, **kwargs):
        call, lengths = make_case(*pos, **kwargs)
        active_pages = call["k"].shape[0]
        bytes_per_page = call["k"][0].numel() * call["k"].element_size()
        pool_pages = max(
            active_pages, triton.cdiv(int(args.kv_storage_gib * 2**30), bytes_per_page)
        )
        lower = active_pages // 2
        upper = pool_pages - (active_pages - lower)
        for name in ("k", "v"):
            old = call[name]
            pool = torch.empty(
                (pool_pages, *old.shape[1:]), dtype=old.dtype, device=old.device
            )
            pool[:lower].copy_(old[:lower])
            pool[upper:].copy_(old[lower:])
            call[name] = pool
        table = call["block_table"]
        table.copy_(torch.where(table >= lower, table + upper - lower, table))
        assert call["k"].untyped_storage().nbytes() > 2**31
        assert call["v"].untyped_storage().nbytes() > 2**31
        assert int(table.max()) * bytes_per_page > 2**31
        return call, lengths

    @contextmanager
    def steer(ua, row, observed):
        with stock_steer(ua, row, observed):
            observed["harness:kv_storage"] = {
                "min_gib_per_tensor": args.kv_storage_gib,
                "live_addresses_above_2gib": True,
            }
            if row["producer"] != "gluon3d":
                yield
                return
            loader = ua.get_unified_attention_config
            available = ua.is_3d_gluon_available

            def use_gluon(params, backend):
                return (backend == "gluon" and target(params)) or available(
                    params, backend
                )

            def config(op, params, backend="triton", **kwargs):
                selected = loader(op, params, backend=backend, **kwargs)
                if op == "attn_3d" and backend == "gluon":
                    for source, destination in (
                        ("warps", "num_warps"),
                        ("waves", "waves_per_eu"),
                        ("block_m", "BLOCK_M"),
                    ):
                        if source in row:
                            selected[destination] = row[source]
                observed[f"{backend}:{op}"] = selected.copy()
                return selected

            with patch.object(ua, "is_3d_gluon_available", use_gluon), patch.object(
                ua, "get_unified_attention_config", config
            ), patch.object(
                ua,
                "_gfx12_split_rebalance",
                lambda params, tile: (row["segments"], None),
            ):
                yield

    with patch.object(bench, "make_case", large_case), patch.object(
        bench, "candidates", candidates
    ), patch.object(bench, "steer", steer):
        bench.main()


if __name__ == "__main__":
    main()
