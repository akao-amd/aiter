# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Reference ownership and selected frontend flags, without device launches."""

from contextlib import contextmanager
import importlib
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from ow_bench import fc1_wide_n_bound_reference as ref


@pytest.fixture(autouse=True)
def reference_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "tc"))


@pytest.mark.parametrize("entrypoint", ("serving", "energy"))
def test_entrypoint_imports_shared_gate_and_reference(entrypoint):
    module = importlib.import_module("ow_bench.fc1_wide_n_bound_" + entrypoint)
    assert module.gate is ref.gate
    assert module.candidate_call is ref.call
    assert module.reference is ref.reference


@pytest.mark.parametrize("fused", (False, True))
@pytest.mark.parametrize(
    "original,wide_n", ((False, False), (False, True), (True, False))
)
def test_selected_keeps_gather_choice_and_wrapper_identity(fused, original, wide_n):
    candidate = NS(
        _GPT_OSS_FC1_WIDE_N=False, _FC1_WEIGHT_N_BOUND=False, moe_gemm_a8w4=object()
    )
    baseline = NS(moe_gemm_a8w4=object())
    route, quant = object(), object()
    front = NS(_FUSED_GATHER_QUANT=fused)

    def importer():
        return route, candidate.moe_gemm_a8w4, quant

    front._import_aiter_w4a8 = importer
    launch_audit = ref.gate.LaunchAudit
    original_cache = os.environ["TRITON_CACHE_DIR"]

    @contextmanager
    def config(front, moe, route):
        assert moe is (baseline if original else candidate)
        with patch.object(front, "_FUSED_GATHER_QUANT", True):
            yield

    with patch.object(ref, "reference", lambda: (baseline, {})), patch.object(
        ref.gate, "b12_config", config
    ):
        with ref.selected(
            front, candidate, route, wide_n, original=original
        ) as selected:
            expected_cache = (
                str(Path(original_cache).parent / "B12_reference/tc")
                if original
                else original_cache
            )
            assert os.environ["TRITON_CACHE_DIR"] == expected_cache
            assert selected is (baseline if original else candidate)
            assert front._FUSED_GATHER_QUANT is fused
            assert front._import_aiter_w4a8() == (route, selected.moe_gemm_a8w4, quant)
            assert ref.gate.LaunchAudit.func is launch_audit
            assert ref.gate.LaunchAudit.keywords == dict(
                wide_n=wide_n, weight_n_bound=wide_n
            )
            assert candidate._GPT_OSS_FC1_WIDE_N is (wide_n if not original else False)
        assert front._FUSED_GATHER_QUANT is fused
        assert front._import_aiter_w4a8 is importer
        assert candidate._GPT_OSS_FC1_WIDE_N is False
        assert ref.gate.LaunchAudit is launch_audit
        assert os.environ["TRITON_CACHE_DIR"] == original_cache


def test_original_cannot_be_wide_n():
    with pytest.raises(AssertionError):
        with ref.selected(None, None, None, True, original=True):
            pass


def test_mode_requires_bool():
    with pytest.raises(AssertionError):
        with ref.selected(None, None, None, 1):
            pass


@pytest.mark.parametrize(
    "original,enabled", ((False, False), (False, True), (True, False))
)
def test_exception_restores_frontend_feature_auditor_and_cache(original, enabled):
    candidate = NS(
        _GPT_OSS_FC1_WIDE_N=False, _FC1_WEIGHT_N_BOUND=False, moe_gemm_a8w4=object()
    )
    baseline = NS(moe_gemm_a8w4=object())
    route, quant = object(), object()
    front = NS(_FUSED_GATHER_QUANT=False)

    def importer():
        return route, candidate.moe_gemm_a8w4, quant

    front._import_aiter_w4a8 = importer
    auditor = ref.gate.LaunchAudit
    cache = os.environ["TRITON_CACHE_DIR"]

    @contextmanager
    def config(front, moe, route):
        with patch.object(front, "_FUSED_GATHER_QUANT", True):
            yield

    with patch.object(ref, "reference", lambda: (baseline, {})), patch.object(
        ref.gate, "b12_config", config
    ):
        with pytest.raises(RuntimeError, match="capture failed"):
            with ref.selected(front, candidate, route, enabled, original=original):
                raise RuntimeError("capture failed")
    assert front._FUSED_GATHER_QUANT is False
    assert front._import_aiter_w4a8 is importer
    assert candidate._GPT_OSS_FC1_WIDE_N is False
    assert ref.gate.LaunchAudit is auditor
    assert os.environ["TRITON_CACHE_DIR"] == cache
