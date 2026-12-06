"""BRIEF v1 + Amendment1: native split-domain, tail and replay gates."""

import aiter  # noqa: F401
import pytest

from ow_bench.attention_warp_split import validate_case, validate_unbacked


CASES = [
    (name, fmt, bank)
    for name in ("edge-strided", "small-cancel", "no-sinks", "primary")
    for fmt in ("bf16", "fp8-shift4")
    for bank in (0, 1)
]


@pytest.mark.parametrize(
    "name,fmt,bank", CASES, ids=[f"{name}-{fmt}-{bank}" for name, fmt, bank in CASES]
)
def test_gpu_warp_split_numerics_and_replay(name, fmt, bank):
    validate_case(name, fmt, bank)


@pytest.mark.parametrize(
    "fmt,rows", [(fmt, rows) for fmt in ("bf16", "fp8-shift4") for rows in (1, 8)]
)
def test_gpu_warp_split_unbacked_guard(fmt, rows):
    validate_unbacked(fmt, rows)
