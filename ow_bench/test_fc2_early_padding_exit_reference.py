# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Reference binding and flag restoration without device work."""
from contextlib import contextmanager
import importlib
from types import SimpleNamespace as NS
from unittest.mock import patch
import pytest
from ow_bench import fc2_early_padding_exit_reference as ref


@pytest.mark.parametrize("entrypoint", ("serving", "energy"))
def test_shared_imports(entrypoint):
    mod = importlib.import_module("ow_bench.fc2_early_padding_exit_" + entrypoint)
    assert (
        mod.gate is ref.gate
        and mod.candidate_call is ref.call
        and mod.reference is ref.reference
    )


@pytest.mark.parametrize("fused", (False, True))
@pytest.mark.parametrize(
    "original,enabled", ((True, False), (False, False), (False, True))
)
def test_selected_identity_restoration(fused, original, enabled):
    candidate = NS(_GPT_OSS_FC2_EARLY_PADDING_EXIT=False, moe_gemm_a8w4=object())
    baseline = NS(moe_gemm_a8w4=object())
    front = NS(_FUSED_GATHER_QUANT=fused)
    route, quant = object(), object()

    def importer():
        return route, candidate.moe_gemm_a8w4, quant

    front._import_aiter_w4a8 = importer
    audit = ref.gate.LaunchAudit

    @contextmanager
    def config(front, moe, route):
        assert moe is (baseline if original else candidate)
        with patch.object(front, "_FUSED_GATHER_QUANT", True):
            yield

    with patch.object(ref, "reference", lambda: (baseline, {})), patch.object(
        ref.gate, "b13_config", config
    ):
        with pytest.raises(RuntimeError):
            with ref.selected(
                front, candidate, route, enabled, original=original
            ) as selected:
                assert selected is (baseline if original else candidate)
                assert front._FUSED_GATHER_QUANT is fused
                assert front._import_aiter_w4a8() == (
                    route,
                    selected.moe_gemm_a8w4,
                    quant,
                )
                assert ref.gate.LaunchAudit.func is audit
                assert ref.gate.LaunchAudit.keywords == dict(early_padding_exit=enabled)
                assert candidate._GPT_OSS_FC2_EARLY_PADDING_EXIT is (
                    enabled and not original
                )
                raise RuntimeError("restore witness")
    assert candidate._GPT_OSS_FC2_EARLY_PADDING_EXIT is False
    assert front._FUSED_GATHER_QUANT is fused and front._import_aiter_w4a8 is importer
    assert ref.gate.LaunchAudit is audit


@pytest.mark.parametrize("mode", (0, 1, None, "true"))
def test_invalid_mode(mode):
    with pytest.raises(AssertionError):
        with ref.selected(None, None, None, mode):
            pass


def test_reference_cannot_select_candidate():
    with pytest.raises(AssertionError):
        with ref.selected(None, None, None, True, original=True):
            pass
