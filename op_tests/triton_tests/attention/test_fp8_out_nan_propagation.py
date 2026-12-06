# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment 1 (ow_opus, B14 candidate)
"""NaN-propagating FP8 attention-output clamp in the split-KV reduce kernels.

Candidate: the FP8-output clamp in reduce_segments_gluon, reduce_segments_split_rebalance_gluon
and the Triton reduce_segments uses propagate_nan=ALL. Stock (B13) used the default (NONE), which
lowers to v_med3_num_f32 and turns a NaN into a finite +-448 code.

The stock arm is the exact B13 source of those modules: it is reconstructed from the candidate
files by removing only the change, its git blob id is checked against B13, and it is imported
from a separate file, so both arms run in one process on the same inputs. Required:
  * every element whose candidate output is not NaN is byte-identical to stock;
  * every candidate NaN element is a stock saturation code (+-448) and NaN in the BF16-output
    run of the same attention (the BF16 path has no clamp and propagates NaN);
  * live rows without injected NaN are byte-identical (no NaN at all);
  * an injected FP8 NaN in V propagates to exactly the BF16 NaN mask;
  * all three changed reduce kernels are exercised natively, and the candidate ISA contains
    the NaN select (extra unordered compares).
"""

import functools
import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

import aiter
import aiter.ops.triton.attention.unified_attention as ua
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import e4m3_dtype
from op_tests.triton_tests.attention.mha_test_utils import paged_decode_case

B13 = "0c3a6eb293beb9aa5e01ad536b822dbaa0fbf30d"
GLUON = "aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_reduce.py"
TRITON = "aiter/ops/triton/_triton_kernels/attention/unified_attention.py"
MARK = ", propagate_nan=tl.PropagateNan.ALL"
GLUON_IMPORT = "import triton.language as tl\n"
NAN_CODES = (0x7F, 0xFF)
SAT_CODES = (0x7E, 0xFE)  # +448, -448 in e4m3fn
ROOT = Path(aiter.__file__).resolve().parents[1]
OUT = Path(os.environ.get("OPUS_FP8NAN_OUT", "/tmp/opus_fp8nan"))


def _git_blob(text):
    return subprocess.run(
        ["git", "hash-object", "--stdin"], input=text.encode(), capture_output=True, check=True
    ).stdout.decode().strip()


def _load_stock(rel, strip_import):
    text = (ROOT / rel).read_text()
    assert text.count(MARK) == (2 if strip_import else 1), rel
    stock = text.replace(MARK, "")
    if strip_import:
        assert stock.count(GLUON_IMPORT) == 1
        stock = stock.replace(GLUON_IMPORT, "", 1)
    expected = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", f"{B13}:{rel}"],
        capture_output=True, check=True,
    ).stdout.decode().strip()
    assert _git_blob(stock) == expected, f"stock reconstruction of {rel} is not B13"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("stock_" + Path(rel).name)
    path.write_text(stock)
    spec = importlib.util.spec_from_file_location("opus_b13_" + Path(rel).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Spy:
    def __init__(self, kernel, name, log):
        self.kernel, self.name, self.log = kernel, name, log

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            compiled = launch(*args, **kwargs)
            asm = compiled.asm.get("amdgcn", "") if hasattr(compiled, "asm") else ""
            self.log.append(dict(kernel=self.name, nan_cmp=asm.count("v_cmp_u_f32"), asm=asm))
            return compiled

        return run


@functools.lru_cache(maxsize=1)
def _stock():
    return _load_stock(GLUON, True), _load_stock(TRITON, False)


def _run(case, arm, out_dtype, output_scale, backend, log):
    sg, st = _stock()
    kernels = dict(
        _reduce_segments_kernel_gfx1250=(ua._reduce_segments_kernel_gfx1250, sg.reduce_segments_gluon),
        _reduce_segments_split_rebalance_kernel_gfx1250=(
            ua._reduce_segments_split_rebalance_kernel_gfx1250,
            sg.reduce_segments_split_rebalance_gluon,
        ),
        reduce_segments=(ua.reduce_segments, st.reduce_segments),
    )
    saved = {k: getattr(ua, k) for k in kernels}
    try:
        for name, (cand, stock) in kernels.items():
            setattr(ua, name, Spy(cand if arm == "candidate" else stock, f"{arm}:{name}", log))
        out = torch.empty(case.output.shape, dtype=out_dtype, device=case.output.device)
        ua.unified_attention(
            out=out,
            output_scale=output_scale if out_dtype == e4m3_dtype else None,
            backend=backend,
            **case.kwargs,
        )
        torch.cuda.synchronize()
        return out
    finally:
        for k, v in saved.items():
            setattr(ua, k, v)


def _compare(cand8, stock8, bf16, live_rows):
    c = cand8.view(torch.uint8).cpu()
    s = stock8.view(torch.uint8).cpu()
    b_nan = torch.isnan(bf16.float()).cpu()
    c_nan = (c == NAN_CODES[0]) | (c == NAN_CODES[1])
    s_nan = (s == NAN_CODES[0]) | (s == NAN_CODES[1])
    s_sat = (s == SAT_CODES[0]) | (s == SAT_CODES[1])
    assert not bool(s_nan.any()), "stock FP8 output must never hold NaN (med3_num clamp)"
    assert torch.equal(c[~c_nan], s[~c_nan]), "non-NaN candidate bytes differ from stock"
    assert bool(s_sat[c_nan].all()), "candidate NaN where stock was not a saturation code"
    assert torch.equal(c_nan, b_nan), "candidate FP8 NaN mask differs from the BF16 NaN mask"
    live = torch.zeros(c.shape[0], dtype=torch.bool)
    live[:live_rows] = True
    return dict(
        candidate_nan=int(c_nan.sum()),
        candidate_nan_live_rows=int(c_nan[live].sum()),
        stock_saturated=int(s_sat.sum()),
        bf16_nan=int(b_nan.sum()),
        identical_non_nan_bytes=True,
    )


CASES = {
    # served primary: 166 live + 2 empty slots = 168 metadata slots -> primary split 2,
    # Triton decode_2h producer, gluon reduce_segments_gluon.
    "served_split2_gluon": dict(batch=166, kv=2049, backend=None),
    # same batch through the Triton backend: Triton reduce_segments.
    "triton_reduce": dict(batch=166, kv=2049, backend="triton"),
    # gluon 3D producer with the split rebalance: reduce_segments_split_rebalance_gluon.
    # The gfx1250 Gluon 3D path needs a shuffled KV cache (is_3d_gluon_available); all-decode
    # on gfx1250 routes to 3D, and the gluon backend then takes the split rebalance reduce.
    "gluon_rebalance": dict(batch=6, kv=8193, backend="gluon", shuffled=True),
}


@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("name", list(CASES))
@torch.inference_mode()
def test_fp8_out_nan_propagation(name, inject):
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 only")
    from op_tests.triton_tests.attention.test_unified_attention import (
        generate_data,
        shuffle_kv_cache,
    )

    spec = CASES[name]
    torch.manual_seed(1206)
    case = paged_decode_case(generate_data, (32, 4), spec["batch"], spec["kv"], True, True)
    live_rows = int(case.live)
    if inject:
        # FP8 NaN code in V of row 0's first page, token 5, KV head 0, dim 3: a token with
        # non-zero probability for every query head of that KV head in row 0.
        page = int(case.kwargs["block_table"][0, 0])
        case.kwargs["v"].view(torch.uint8)[page, 5, 0, 3] = 0x7F
    if spec.get("shuffled"):
        # Shuffle after the injection so the NaN sits at the same logical token / head / dim.
        k, v = shuffle_kv_cache(case.kwargs["k"], case.kwargs["v"])
        case.kwargs.update(k=k, v=v, shuffled_kv_cache=True)
    v_descale = case.kwargs["v_descale"]
    output_scale = (v_descale.float().reshape(1) * 2.0**-4).to(torch.float32)
    log = []
    cand = _run(case, "candidate", e4m3_dtype, output_scale, spec["backend"], log)
    stock = _run(case, "stock", e4m3_dtype, output_scale, spec["backend"], log)
    bf16 = _run(case, "candidate", torch.bfloat16, None, spec["backend"], log)
    result = _compare(cand, stock, bf16, live_rows)
    if inject:
        assert result["candidate_nan_live_rows"] > 0, "injected NaN did not reach a live row"
    else:
        assert result["candidate_nan_live_rows"] == 0, "NaN in a live row without injection"
    used = sorted({e["kernel"].split(":", 1)[1] for e in log if e["kernel"].startswith("candidate:")})
    cand_fp8 = [e for e in log if e["kernel"].startswith("candidate:")][:1]
    stock_fp8 = [e for e in log if e["kernel"].startswith("stock:")][:1]
    assert cand_fp8 and stock_fp8, "no reduce kernel ran"
    # The candidate's NaN select adds unordered compares (v_cmp_u_f32) before the FP8 cvt.
    assert cand_fp8[0]["nan_cmp"] > stock_fp8[0]["nan_cmp"], "ISA NaN-select check"
    record = dict(case=name, inject=inject, reduce_kernels=used, live_rows=live_rows, **result)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "records.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    asm_dir = OUT / "asm"
    asm_dir.mkdir(exist_ok=True)
    for e in cand_fp8 + stock_fp8:
        digest = hashlib.sha256(e["asm"].encode()).hexdigest()[:16]
        (asm_dir / f"{e['kernel'].replace(':', '_')}_{digest}.s").write_text(e["asm"])


def test_coverage_of_all_changed_kernels():
    """Runs last (definition order): every changed reduce kernel was exercised natively
    (controller rule: B14 integrates only natively exercised sites)."""
    if arch_info.get_arch() != "gfx1250":
        pytest.skip("gfx1250 only")
    used = set()
    for line in (OUT / "records.jsonl").read_text().splitlines():
        used.update(json.loads(line)["reduce_kernels"])
    (OUT / "coverage.json").write_text(json.dumps(dict(
        used=sorted(used),
        split_rebalance_exercised="_reduce_segments_split_rebalance_kernel_gfx1250" in used,
    )))
    assert used >= {
        "_reduce_segments_kernel_gfx1250",
        "reduce_segments",
        "_reduce_segments_split_rebalance_kernel_gfx1250",
    }, used
