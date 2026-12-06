"""BRIEF v1 + Amendment1: private certificates and B12 public attention flow."""

import pytest
import torch

from ow_bench.attention_zero_v_prefetch_unit import (
    validate_finite,
    validate_nonfinite,
    validate_transitions,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="native gfx1250 required"
)


@pytest.mark.parametrize(
    "name",
    (
        "edge-strided",
        "small-cancel",
        "no-sinks",
        "primary",
        "secondary",
        "one-page",
        "three-pages",
        "segment-two-pages",
        "segment-five-pages",
    ),
)
@pytest.mark.parametrize("fmt", ("bf16", "fp8-shift4"))
def test_gpu_zero_v_prefetch_finite_and_certificate_replay(name, fmt):
    validate_finite(name, fmt)


@pytest.mark.parametrize("field", ("k", "v"))
@pytest.mark.parametrize("tail", (False, True))
def test_gpu_zero_v_prefetch_nonfinite_fallback(field, tail):
    validate_nonfinite(field, tail)


@pytest.mark.parametrize("pattern", ("alternating", "zero-runs"))
@pytest.mark.parametrize("fmt", ("bf16", "fp8-shift4"))
def test_gpu_zero_v_prefetch_transport_transitions(pattern, fmt):
    validate_transitions(pattern, fmt)
