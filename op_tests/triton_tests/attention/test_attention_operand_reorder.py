"""BRIEF.md v1 + Amendment1: actual public ABI and fixed numerical gates."""

import pytest
import torch

if __package__:
    from op_tests.triton_tests.attention.test_unified_attention_register_kv import (
        metadata_case,
        scope_params,
        ua,
    )
else:
    from test_unified_attention_register_kv import metadata_case, scope_params, ua

from ow_bench.attention_operand_reorder import VARIANTS, steer, validate


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("slots,live", [(168, 168), (168, 8), (48, 44), (48, 8)])
def test_public_load_widths_preserve_split_and_fp32_partials(
    monkeypatch, variant, slots, live
):
    monkeypatch.setattr(ua, "DEVICE_ARCH", "gfx1250")
    monkeypatch.setattr(ua, "IS_DEVICE_ARCH_GFX12", True)
    monkeypatch.setattr(ua, "get_num_sms", lambda: 96)
    monkeypatch.setattr(ua, "_UA_PRIMARY_DECODE_SPLIT", True)
    monkeypatch.setattr(ua.arch_info, "get_arch", lambda: "gfx1250")
    original_empty = torch.empty

    def empty(*args, **kwargs):
        kwargs["device"] = "meta"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    actual = []

    class Recorder:
        def __getitem__(self, grid):
            def launch(**kwargs):
                actual.append((tuple(grid), kwargs))

            return launch

    monkeypatch.setattr(
        ua, "kernel_unified_attention_decode_2h_register_kv", Recorder()
    )
    monkeypatch.setattr(ua, "_reduce_segments_gfx1250", lambda *args, **kwargs: None)
    observed = {}
    with steer(ua, variant, observed):
        ua.unified_attention(**metadata_case(slots, live))
    assert len(actual) == len(observed["producer"]) == len(observed["reduce"]) == 1
    grid, args = actual[0]
    split = 2 if slots == 168 else 8
    assert grid == (2, live, split)
    assert args["segm_output_ptr"].shape == (live, 32, split, 64)
    assert args["segm_output_ptr"].dtype == torch.float32
    assert args["K_WIDTH"] == 8 and args["NUM_SEGMENTS_PER_SEQ"] == split
    assert "LOAD_VARIANTS" not in args
    selected = observed["configs"]["gluon:attn_decode_2h_register_kv"]
    row = selected["LOAD_VARIANTS"][variant]
    assert args["K_LOAD_WIDTH"] == row["K_LOAD_WIDTH"]
    assert args["V_LOAD_WIDTH"] == row["V_LOAD_WIDTH"]
    assert observed["producer"][0]["variant"] == variant
    assert observed["producer"][0]["scratch_dtype"] == "torch.float32"


def test_load_variant_mutation_does_not_change_cached_default(monkeypatch):
    monkeypatch.setattr(ua.arch_info, "get_arch", lambda: "gfx1250")
    params = scope_params()
    params.num_2d_prgms = 168 * 4
    params.num_sms = 96
    first = ua.get_unified_attention_config(
        "attn_decode_2h_register_kv", params, backend="gluon"
    )
    first["LOAD_VARIANTS"]["kv-wide"]["K_LOAD_WIDTH"] = -1
    second = ua.get_unified_attention_config(
        "attn_decode_2h_register_kv", params, backend="gluon"
    )
    assert second["K_LOAD_WIDTH"] == second["V_LOAD_WIDTH"] == second["K_WIDTH"] == 8
    assert second["LOAD_VARIANTS"]["kv-wide"]["K_LOAD_WIDTH"] == 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Controller GPU required")
@pytest.mark.parametrize("variant", VARIANTS[1:])
@pytest.mark.parametrize("fp8", [False, True])
def test_gpu_wide_load_edge_replay(variant, fp8):
    from ow_bench.attention_register_kv import make_fixture

    fixture = make_fixture(168, 8, 2049, edges=True, dtype=torch.int64, output_fp8=fp8)
    record = validate(ua, fixture, variant)
    assert record["status"] == "pass" and record["odd_page_length_replay"]
    assert record["eager"]["relative_rms"] <= 0.002
    assert record["replay_q_change"]["relative_rms"] <= 0.002
