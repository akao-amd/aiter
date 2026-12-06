# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment 1 (ow_opus, B14 promotion gate F1)
"""Served TP2-32k shape for the FP8-output NaN clamp: B13 vs candidate through the public wrapper."""

from types import SimpleNamespace

import pytest
import torch
import triton

from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import e4m3_dtype
from op_tests.triton_tests.attention import test_fp8_out_nan_propagation as base

SLOTS = 168
MAX_KV = 32768


def _served_case():
    from op_tests.triton_tests.attention.test_unified_attention import generate_data

    # 168 live decode rows, contexts 0.8..1.0 x 32768 like the served random-ids recipe.
    seq_lens = [(1, MAX_KV - (i * 7919) % (MAX_KV // 5)) for i in range(SLOTS)]
    pages = SLOTS * triton.cdiv(MAX_KV, 64) + 1
    out = generate_data(
        seq_lens=seq_lens,
        num_blocks=pages,
        block_size=64,
        head_size=64,
        num_heads=(32, 4),
        q_dtype=e4m3_dtype,
        kv_dtype=e4m3_dtype,
        out_dtype=torch.bfloat16,
        device="cuda",
    )
    (query, key_cache, value_cache, _, _, sinks, output, cu_q, kv_lens, max_q, max_kv,
     scale, window, block_tables, _, _, q_descale, k_descale, v_descale, _) = out
    assert block_tables.shape[0] == SLOTS and int(kv_lens.min()) > 0
    kwargs = dict(
        q=query, k=key_cache, v=value_cache, cu_seqlens_q=cu_q, seqused_k=kv_lens,
        max_seqlen_q=max_q, max_seqlen_k=max_kv, softmax_scale=scale, causal=True,
        window_size=window, block_table=block_tables, softcap=0, q_descale=q_descale,
        k_descale=k_descale, v_descale=v_descale, sinks=sinks.to(torch.bfloat16),
    )
    return SimpleNamespace(kwargs=kwargs, output=output, live=int(cu_q[-1].item()))


@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("shift", [2, 4, 5])
@torch.inference_mode()
def test_served_shape_fp8_out_nan(shift, inject):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 only")
    case = _served_case()
    assert case.live == SLOTS
    if inject:
        # Positive poison in a live row: V token 5 of row 7's first page, KV head 1, dim 11.
        page = int(case.kwargs["block_table"][7, 0])
        case.kwargs["v"].view(torch.uint8)[page, 5, 1, 11] = 0x7F
    output_scale = (case.kwargs["v_descale"].float().reshape(1) * 2.0**-shift).to(torch.float32)
    log = []
    cand = base._run(case, "candidate", e4m3_dtype, output_scale, None, log)
    stock = base._run(case, "stock", e4m3_dtype, output_scale, None, log)
    bf16 = base._run(case, "candidate", torch.bfloat16, None, None, log)
    result = base._compare(cand, stock, bf16, case.live)
    used = {e["kernel"].split(":", 1)[1] for e in log}
    assert used == {"_reduce_segments_kernel_gfx1250"}, used  # served split 2 -> Gluon reduce
    if inject:
        assert result["candidate_nan_live_rows"] > 0 and result["bf16_nan"] > 0
    else:
        assert result["candidate_nan"] == 0 and result["bf16_nan"] == 0
    base.OUT.mkdir(parents=True, exist_ok=True)
    with (base.OUT / "served_shape.jsonl").open("a") as f:
        import json

        f.write(json.dumps(dict(shift=shift, inject=inject, rows=case.live, max_kv=MAX_KV, **result)) + "\n")
