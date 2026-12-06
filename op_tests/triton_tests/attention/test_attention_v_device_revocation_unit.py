"""BRIEF v1 + Amendment1: device revoke before returning writable V."""

import aiter  # noqa: F401
import pytest
import torch

from ow_bench.attention_v_device_revocation_unit import validate_revocation

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="native gfx1250 required"
)


@pytest.mark.parametrize("name", ("bounded", "edge-strided", "primary", "secondary"))
@pytest.mark.parametrize("fmt", ("bf16", "fp8-shift4"))
@pytest.mark.parametrize("poison", ("full", "tail"))
def test_gpu_captured_attention_permanent_device_revoke(name, fmt, poison):
    validate_revocation(name, fmt, poison)
