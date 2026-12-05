"""BRIEF.md v1 + Amendment1: diagnostic metrics cannot relax the REQ14 gate."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ow_bench.attention_register_kv_numerics import (
    VARIANTS,
    metric,
    steer,
    valid_partials,
)


@pytest.mark.parametrize("error", [0.0, 0.001, 0.00199, 0.0020683, 0.004, 0.1])
def test_fixed_output_bound(error):
    ref = torch.ones(32)
    actual = ref + error
    result = metric(actual, ref, output=True)
    assert result["fixed_rms_gate_passed"] == (error < 0.002)
    assert result["output_gate_passed"] == (error < 0.002)


@pytest.mark.parametrize("fp8", [False, True])
def test_large_error_does_not_pass_fp8_exception(fp8):
    result = metric(torch.ones(32) * 1.1, torch.ones(32), output=True, fp8=fp8)
    assert not result["output_gate_passed"]


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_nonfinite_active_output_is_rejected(value):
    with pytest.raises(AssertionError):
        metric(torch.tensor([value]), torch.ones(1), output=True)


def test_unused_partials_are_excluded_before_finite_check():
    lengths = torch.tensor([0, 1, 64, 65, 129, 2049], dtype=torch.int64)
    fixture = dict(call=dict(seqused_k=lengths))
    split = 2
    output = torch.full((6, 32, split, 64), float("nan"))
    maximum = torch.full(output.shape[:-1], float("nan"))
    expsum = maximum.clone()
    for seq, length in enumerate(lengths.tolist()):
        tiles = (length + split * 64 - 1) // (split * 64)
        for segment in range(split):
            if segment * tiles * 64 < length:
                output[seq, :, segment] = 1
                maximum[seq, :, segment] = 2
                expsum[seq, :, segment] = 3
    selected = valid_partials(fixture, (output, maximum, expsum))
    assert selected[0].shape == (8 * 32, 64)
    assert selected[1].shape == selected[2].shape == (8 * 32,)
    assert all(bool(torch.isfinite(t).all()) for t in selected)


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v["name"])
def test_variant_steering_restores_config_and_records_actual_launch(variant):
    row = dict(num_stages=3, num_warps=1, K_WIDTH=16)
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda **kwargs: launches.append((grid, kwargs))

    stock, register = Kernel(), Kernel()

    def loader(*args, **kwargs):
        return row

    ua = SimpleNamespace(
        _UA_REGISTER_KV=False,
        _UA_PRIMARY_DECODE_SPLIT=False,
        get_unified_attention_config=loader,
        kernel_unified_attention_decode_2h=stock,
        kernel_unified_attention_decode_2h_register_kv=register,
    )
    observed = {}
    with steer(ua, variant, observed):
        op = "attn_decode_2h_register_kv" if variant["register"] else "attn_decode_2h"
        config = ua.get_unified_attention_config(op, None)
        kernel = (
            ua.kernel_unified_attention_decode_2h_register_kv
            if variant["register"]
            else ua.kernel_unified_attention_decode_2h
        )
        kernel[(2, 168, 2)](
            **config,
            NUM_SEGMENTS_PER_SEQ=2,
            seq_lens_ptr=torch.ones(168, dtype=torch.int64),
        )
    assert row == dict(num_stages=3, num_warps=1, K_WIDTH=16)
    assert ua.get_unified_attention_config is loader
    assert ua.kernel_unified_attention_decode_2h is stock
    assert ua.kernel_unified_attention_decode_2h_register_kv is register
    assert not ua._UA_REGISTER_KV and not ua._UA_PRIMARY_DECODE_SPLIT
    assert len(launches) == len(observed["producer"]) == 1
    assert observed["producer"][0]["register"] == variant["register"]


@pytest.mark.parametrize("failed", [False, True])
def test_bench_saves_shape_before_aborting_on_numerics(tmp_path, failed):
    # Execute the actual nested helpers so an early failure leaves a useful JSON.
    source = Path(__file__).with_name("attention_register_kv.py").read_text()
    tree = ast.parse(source)
    helpers = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name in ("save", "validate_and_record")
    ]
    assert len(helpers) == 2
    output = tmp_path / "result.json"
    result = dict(completed=False, correctness=[], blocks=[])

    def validate(fixture):
        assert not failed, "(0.0020683, 1.89e-5, 0.00916)"
        return dict(status="pass")

    namespace = dict(
        json=json,
        args=SimpleNamespace(json=output),
        result=result,
        validate_fixture=lambda ua, fixture: validate(fixture),
        ua=None,
    )
    exec(
        compile(
            ast.Module(body=helpers, type_ignores=[]), "actual_bench_helpers", "exec"
        ),
        namespace,
    )
    call = namespace["validate_and_record"]
    if failed:
        with pytest.raises(AssertionError):
            call(None, point="tp2-32k", output_fp8=False, served=True)
    else:
        call(None, point="tp2-32k", output_fp8=False, served=True)
    saved = json.loads(output.read_text())
    assert saved["completed"] is False and saved["blocks"] == []
    if failed:
        assert saved["failed_correctness_case"]["point"] == "tp2-32k"
        assert saved["failed_correctness_case"]["output_fp8"] is False
        assert saved["failed_correctness_case"]["error_type"] == "AssertionError"
        assert not saved["correctness"]
    else:
        assert len(saved["correctness"]) == 1
        assert "active_correctness_case" not in saved
