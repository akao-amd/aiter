# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Benchmark-only buffer override; never mutate the cached tuning dictionary."""

from copy import deepcopy


def select_config(original, buffers, m, n, k, routing_data, out_mx_quant=False):
    assert type(buffers) is int and buffers in (1, 2, 3)
    config = original(m, n, k, routing_data, out_mx_quant)
    if not (
        (m, n, k) == (672, 3072, 2944)
        and routing_data.block_m == 16
        and routing_data.n_expts_tot == 128
        and routing_data.n_expts_act == 4
        and not out_mx_quant
    ):
        return config
    assert tuple(
        config[key]
        for key in ("block_m", "num_warps", "num_ctas", "split_k", "persistent_iters")
    ) == (16, 4, 1, 1, 1)
    paired = config["up_row_tiles"]
    assert tuple(
        paired[key] for key in ("factor", "block_n", "block_k", "num_buffers")
    ) == (2, 128, 128, 3)
    if buffers == 3:
        return config
    selected = deepcopy(config)
    selected["up_row_tiles"]["num_buffers"] = buffers
    return selected
