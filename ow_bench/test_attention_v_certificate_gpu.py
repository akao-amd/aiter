# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Native single-stream certificate unit; no production ownership claim."""

import pytest
import torch

from ow_bench.attention_v_certificate_unit import bulk_case, decode_case


def test_gpu_bounded_stored_readback():
    assert torch.cuda.is_available()
    decode_case(4, torch.bfloat16, True, bounded=True)


@pytest.mark.parametrize("slots", (8, 48, 168))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("strided", (False, True))
@pytest.mark.parametrize("heads", (4, 8))
def test_gpu_decode_stored_codes_and_live_graph(slots, dtype, strided, heads):
    decode_case(slots, dtype, strided, heads=heads)


@pytest.mark.parametrize("length", (-1, 0, 1, 63, 64, 65))
@pytest.mark.parametrize("strided", (False, True))
def test_gpu_bulk_all_codes_unknown_tails_and_live_graph(length, strided):
    bulk_case(length, strided)
