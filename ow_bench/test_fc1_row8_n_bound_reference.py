# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Reference ownership and selected frontend flags, without device launches."""

from contextlib import contextmanager
import importlib
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from ow_bench import fc1_row8_n_bound_reference as ref


@pytest.mark.parametrize("entrypoint", ("serving", "energy"))
def test_entrypoint_imports_shared_gate_and_reference(entrypoint):
    module = importlib.import_module("ow_bench.fc1_row8_n_bound_" + entrypoint)
    assert module.gate is ref.gate
    assert module.candidate_call is ref.call
    assert module.reference is ref.reference


@pytest.mark.parametrize("fused", (False, True))
@pytest.mark.parametrize(
    "original,weight_n_bound", ((False, False), (False, True), (True, False))
)
def test_selected_keeps_gather_choice_and_wrapper_identity(
    fused, original, weight_n_bound
):
    candidate = NS(
        _FC1_WEIGHT_N_BOUND=False,
        _GPT_OSS_FC1_EPILOGUE_ROW8=False,
        moe_gemm_a8w4=object(),
    )
    baseline = NS(moe_gemm_a8w4=object())
    route, quant = object(), object()
    front = NS(_FUSED_GATHER_QUANT=fused)

    def importer():
        return route, candidate.moe_gemm_a8w4, quant

    front._import_aiter_w4a8 = importer
    launch_audit = ref.gate.LaunchAudit

    @contextmanager
    def config(front, moe, route):
        assert moe is (baseline if original else candidate)
        with patch.object(front, "_FUSED_GATHER_QUANT", True):
            yield

    with patch.object(ref, "reference", lambda: (baseline, {})), patch.object(
        ref.gate, "b12_config", config
    ):
        with ref.selected(
            front, candidate, route, weight_n_bound, original=original
        ) as selected:
            assert selected is (baseline if original else candidate)
            assert front._FUSED_GATHER_QUANT is fused
            assert front._import_aiter_w4a8() == (route, selected.moe_gemm_a8w4, quant)
            assert ref.gate.LaunchAudit.func is launch_audit
            assert ref.gate.LaunchAudit.keywords == dict(
                weight_n_bound=weight_n_bound, row8=weight_n_bound
            )
            assert candidate._FC1_WEIGHT_N_BOUND is (
                weight_n_bound if not original else False
            )
        assert front._FUSED_GATHER_QUANT is fused
        assert front._import_aiter_w4a8 is importer
        assert candidate._FC1_WEIGHT_N_BOUND is False
        assert candidate._GPT_OSS_FC1_EPILOGUE_ROW8 is False
        assert ref.gate.LaunchAudit is launch_audit


def test_original_cannot_be_weight_n_bound():
    with pytest.raises(AssertionError):
        with ref.selected(None, None, None, True, original=True):
            pass


def test_mode_requires_bool():
    with pytest.raises(AssertionError):
        with ref.selected(None, None, None, 1):
            pass


@pytest.mark.parametrize(
    "flags", ((False, False), (True, False), (False, True), (True, True))
)
def test_all_four_modes_restore_both_flags_after_error(flags):
    candidate = NS(
        _FC1_WEIGHT_N_BOUND=False,
        _GPT_OSS_FC1_EPILOGUE_ROW8=False,
        moe_gemm_a8w4=object(),
    )
    front = NS(_FUSED_GATHER_QUANT=True)
    front._import_aiter_w4a8 = lambda: (object(), candidate.moe_gemm_a8w4, object())

    @contextmanager
    def config(front, moe, route):
        yield

    with patch.object(ref.gate, "b12_config", config):
        with pytest.raises(RuntimeError):
            with ref.selected(front, candidate, object(), False, flags=flags):
                assert candidate._FC1_WEIGHT_N_BOUND is flags[0]
                assert candidate._GPT_OSS_FC1_EPILOGUE_ROW8 is flags[1]
                raise RuntimeError("intentional restore witness")
    assert candidate._FC1_WEIGHT_N_BOUND is False
    assert candidate._GPT_OSS_FC1_EPILOGUE_ROW8 is False


@pytest.mark.parametrize(
    "flags", ([False, True], (False, 1), (0, False), (False,), (False, False, False))
)
def test_explicit_modes_require_two_real_booleans(flags):
    with pytest.raises(AssertionError):
        with ref.selected(None, None, None, False, flags=flags):
            pass


@pytest.mark.parametrize("flags", ((True, False), (False, True), (True, True)))
def test_reference_cannot_select_either_feature(flags):
    with pytest.raises(AssertionError):
        with ref.selected(None, None, None, False, original=True, flags=flags):
            pass
