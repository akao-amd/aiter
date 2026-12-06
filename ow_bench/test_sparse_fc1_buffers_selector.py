# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""CPU cached-config ownership, real-wrapper launch and fallback witnesses."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from ow_bench.sparse_fc1_buffers_config import select_config
from ow_bench.sparse_fc1_buffers_dispatch import actual_wrapper, scalar_signature


@pytest.mark.parametrize("buffers", (1, 2, 3))
def test_cached_config_ownership(buffers):
    cached = dict(
        block_m=16,
        num_warps=4,
        num_ctas=1,
        split_k=1,
        persistent_iters=1,
        up_row_tiles=dict(factor=2, block_n=128, block_k=128, num_buffers=3),
        other_nested=dict(items=[1, 2]),
    )
    before = deepcopy(cached)
    rd = NS(block_m=16, n_expts_tot=128, n_expts_act=4)
    calls = []

    def original(*args):
        calls.append(args)
        return cached

    selected = select_config(original, buffers, 672, 3072, 2944, rd)
    assert calls == [(672, 3072, 2944, rd, False)]
    assert cached == before
    assert selected == before | {
        "up_row_tiles": before["up_row_tiles"] | {"num_buffers": buffers}
    }
    if buffers == 3:
        assert selected is cached
    else:
        selected["other_nested"]["items"].append(3)
        selected["up_row_tiles"]["factor"] = 4
        assert cached == before


@pytest.mark.parametrize("buffers", (1, 2, 3))
@pytest.mark.parametrize(
    "alter",
    ("small_m", "fc2", "other_n", "other_k", "block_m", "experts", "topk", "out_quant"),
)
def test_selector_fallback_identity(buffers, alter):
    shape = [672, 3072, 2944]
    rd = NS(block_m=16, n_expts_tot=128, n_expts_act=4)
    out = False
    if alter == "small_m":
        shape[0] = 192
    elif alter == "fc2":
        shape[1:] = [2880, 1536]
    elif alter == "other_n":
        shape[1] = 5888
    elif alter == "other_k":
        shape[2] = 2880
    elif alter == "block_m":
        rd.block_m = 32
    elif alter == "experts":
        rd.n_expts_tot = 64
    elif alter == "topk":
        rd.n_expts_act = 8
    elif alter == "out_quant":
        out = True
    original = {"sentinel": object()}
    assert select_config(lambda *args: original, buffers, *shape, rd, out) is original


@pytest.mark.parametrize("buffers", (True, False, 0, 4, 1.0, "2", None))
def test_invalid_mode(buffers):
    with pytest.raises(AssertionError):
        select_config(lambda *args: {}, buffers, 672, 3072, 2944, NS())


@pytest.mark.parametrize("batch", (8, 44, 48, 168))
@pytest.mark.parametrize("buffers", (1, 2, 3))
@pytest.mark.parametrize(
    "paired,general", ((False, False), (True, False), (True, True))
)
def test_actual_wrapper(batch, buffers, paired, general):
    call, ns, cached, _ = actual_wrapper()
    before = deepcopy(cached)
    stock = call(batch, 3, paired=paired, general=general)
    candidate = call(batch, buffers, paired=paired, general=general)
    expected = scalar_signature(stock)
    if batch == 168 and paired:
        expected["NUM_BUFFERS"] = buffers
    assert scalar_signature(candidate) == expected
    assert cached == before
    if batch == 168 and paired:
        assert candidate["BLOCK_M"] == 32 and candidate["grid_n"] == 23
        assert all(
            candidate[k]
            for k in (
                "SPARSE_ROW_WMMA",
                "SPARSE_ROW_EPILOGUE",
                "PACKED_EPILOGUE_STORE",
                "ZERO_PAD_N",
            )
        )
    stock_fc2 = call(batch, 3, fc1=False, paired=paired, general=general)
    candidate_fc2 = call(batch, buffers, fc1=False, paired=paired, general=general)
    assert scalar_signature(candidate_fc2) == scalar_signature(stock_fc2)
    assert cached == before
