"""BRIEF v1 + Amendment1: native unit with private finite-V certificates."""

from dataclasses import replace
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
from unittest.mock import patch

import torch
import triton

from ow_bench import attention_zero_v_prefetch_fixture as fixtures
from ow_bench.attention_zero_v_prefetch_kernel import _kernel_attention_zero_v_prefetch


SPECS = {
    "edge-strided": fixtures.edge_specs()[0],
    "small-cancel": replace(fixtures.edge_specs()[2], slots=168, name="small-cancel"),
    "no-sinks": replace(fixtures.edge_specs()[1], slots=168, name="no-sinks"),
    "primary": fixtures.PRIMARY,
    "secondary": fixtures.SECONDARY,
    "one-page": fixtures.Spec("one-page", 168, 1, 64, 129, 8),
    "three-pages": fixtures.Spec("three-pages", 168, 1, 129, 129, 16),
}
PHASES = (
    "original_valid",
    "changed_unknown",
    "restored_high_valid",
    "one_head_unknown",
)


def certificate_storage(f):
    """Create guarded, initially unknown private words; no production writer ABI."""
    pages = f["spec"].pool_pages
    pool = torch.full(
        (pages * 4 * 8 + 512,), 0xA5, dtype=torch.uint8, device=f["call"]["v"].device
    )
    words = pool[256:-256].view(torch.int64).reshape(pages, 4)
    words.zero_()
    f["certificate_pool"], f["certificate"] = pool, words


def publish(f, policy):
    """Classify stored bytes after fixture writes; incomplete pages remain conservative."""
    words, v = f["certificate"], f["call"]["v"]
    assert policy in ("valid", "unknown", "one-head-unknown")
    # Invalidate first, then synchronously publish only completely finite heads.
    words.zero_()
    if policy != "unknown":
        for begin in range(0, f["ids"].numel(), 512):
            ids = f["ids"][begin : begin + 512]
            finite = (
                torch.isfinite(v.view(torch.uint8)[ids].view(fixtures.FP8).float())
                .all(dim=3)
                .all(dim=1)
            )
            words[ids] = torch.where(finite, -1, 0)
        if policy == "one-head-unknown":
            words[:, ::2] = 0
    torch.cuda.synchronize()


def certificate_guards(f):
    pool = f["certificate_pool"]
    assert bool((pool[:256] == 0xA5).all() & (pool[-256:] == 0xA5).all())


def native_record(compiled, role):
    asm = compiled.asm["amdgcn"]
    root = Path(os.environ["CODEXA_REQ44_OUT"]) / "native"
    root.mkdir(parents=True, exist_ok=True)
    assert all(suffix in compiled.asm for suffix in ("ttgir", "llir", "amdgcn"))
    payloads = {
        key: compiled.asm[key]
        for key in ("ttir", "ttgir", "llir", "amdgcn")
        if key in compiled.asm
    }
    payload_hashes = {
        suffix: hashlib.sha256(value.encode()).hexdigest()
        for suffix, value in payloads.items()
    }
    # Different IR can compile to identical ISA. Address the complete bundle,
    # while retaining each payload's hash and rejecting corrupted saved files.
    bundle_digest = hashlib.sha256(
        json.dumps(payload_hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    hashes = {}
    for suffix, value in payloads.items():
        path = root / f"{role}_{bundle_digest}.{suffix}"
        if path.exists():
            assert path.read_text() == value, path.name
        else:
            with path.open("x") as stream:
                stream.write(value)
        hashes[path.name] = payload_hashes[suffix]
    result = dict(
        role=role,
        name=compiled.name,
        warps=compiled.metadata.num_warps,
        stages=compiled.metadata.num_stages,
        shared=compiled.metadata.shared,
        vgpr=int(re.search(r"\.vgpr_count:\s+(\d+)", asm)[1]),
        private=int(re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", asm)[1]),
        bundle_sha256=bundle_digest,
        assembly_sha256=payload_hashes["amdgcn"],
        artifacts=hashes,
    )
    assert result["private"] == 0
    if role == "candidate":
        assert result["warps"] == 1 and result["stages"] == 3
    return result


def launch(f, use_candidate, snapshot=True):
    """Use the B12 public wrapper/reduce with an opt-in private producer witness."""
    if snapshot:
        fixtures.prelaunch(f)
    call = f["call"]
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    stock_kernel = ua.kernel_unified_attention_decode_2h
    kept = {}

    class Watch:
        arg_names = stock_kernel.arg_names

        def __getitem__(self, grid):
            def run(*pos, **kw):
                bound = dict(zip(self.arg_names, pos)) | kw
                assert grid == (2, f["spec"].slots, f["spec"].split)
                assert bound["NUM_SEGMENTS_PER_SEQ"] == f["spec"].split
                assert bound["IS_Q_FP8"] and bound["num_query_heads"] == 32
                assert (
                    call["k"].dtype
                    == call["v"].dtype
                    == call["q"].dtype
                    == fixtures.FP8
                )
                assert f["certificate"].shape == (call["v"].shape[0], 4)
                assert (
                    f["certificate"].dtype == torch.int64
                    and f["certificate"].is_contiguous()
                )
                assert f["certificate"].device == call["v"].device
                assert bound["stride_v_cache_0"] == 64 * bound["stride_v_cache_1"]
                kernel = (
                    _kernel_attention_zero_v_prefetch if use_candidate else stock_kernel
                )
                if use_candidate:
                    assert "v_finite_bits_ptr" not in bound
                    bound["v_finite_bits_ptr"] = f["certificate"]
                    if "ownership_enable" in f:
                        bound["v_ownership_enable_ptr"] = f["ownership_enable"]
                compiled = kernel[grid](**bound)
                kept.update(
                    {
                        name: bound[name]
                        for name in (
                            "segm_output_ptr",
                            "segm_max_ptr",
                            "segm_expsum_ptr",
                        )
                    }
                )
                kept["native"] = native_record(
                    compiled, "candidate" if use_candidate else "stock-producer"
                )
                return compiled

            return run

    reduce_kernel = ua._reduce_segments_kernel_gfx1250

    class ReduceWatch:
        def __getitem__(self, grid):
            original = reduce_kernel[grid]

            def run(*pos, **kw):
                compiled = original(*pos, **kw)
                kept["reduce_native"] = native_record(compiled, "stock-reduce")
                return compiled

            return run

    with patch.object(ua, "kernel_unified_attention_decode_2h", Watch()), patch.object(
        ua, "_reduce_segments_kernel_gfx1250", ReduceWatch()
    ):
        ua.unified_attention(**call)
    assert kept
    if snapshot:
        torch.cuda.synchronize()
        return {
            name: value.clone() if isinstance(value, torch.Tensor) else value
            for name, value in kept.items()
        } | {"output": call["out"].clone()}
    return kept


def write_check(f, key, actual, expected, nonfinite=False):
    lengths = f["call"]["seqused_k"]
    live = lengths > 0
    split = f["spec"].split
    segment_pages = (lengths + split * 64 - 1) // (split * 64)
    domain = (
        torch.arange(split, dtype=lengths.dtype, device=lengths.device)[None, :]
        * segment_pages[:, None]
        * 64
        < lengths[:, None]
    )
    partial_mask = domain[:, None, :].expand(-1, 32, -1)
    metrics = {}
    for name in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"):
        a, b = actual[name][partial_mask], expected[name][partial_mask]
        metrics[name] = dict(
            bytes_exact=torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            ),
            nan_mask_equal=torch.equal(torch.isnan(a), torch.isnan(b)),
            inf_mask_equal=torch.equal(torch.isinf(a), torch.isinf(b)),
        )
    out, reference = actual["output"], expected["output"]
    record = dict(
        brief="v1 + Amendment1",
        key=key,
        slots=f["spec"].slots,
        split=split,
        nonfinite_contract_witness=nonfinite,
        partials=metrics,
        native=[expected["native"], expected["reduce_native"], actual["native"]],
        empty_bytes_exact=torch.equal(
            out.view(torch.uint8)[~live], reference.view(torch.uint8)[~live]
        ),
        nomination_allowed=False,
    )
    if not nonfinite:
        record.update(fixtures.relative(out, reference, live))
    else:
        stock_partial = expected["segm_output_ptr"]
        candidate_partial = actual["segm_output_ptr"]
        # A positive producer witness is required even when stock's FP8 clamp
        # replaces the NaN by a finite boundary value. Output NaN counts alone
        # could otherwise accept a poison that never reached live attention.
        affected = (torch.isnan(stock_partial) & partial_mask[:, :, :, None]).any(dim=2)
        fp8out = reference.dtype == fixtures.FP8
        record.update(
            output_format="fp8-clamped" if fp8out else "bf16",
            stock_partial_nan=int(torch.isnan(stock_partial[partial_mask]).sum()),
            candidate_partial_nan=int(
                torch.isnan(candidate_partial[partial_mask]).sum()
            ),
            stock_nan=int(torch.isnan(reference.float()[live]).sum()),
            candidate_nan=int(torch.isnan(out.float()[live]).sum()),
            affected_output_elements=int(affected.sum()),
            live_output_bytes_exact=torch.equal(
                out.view(torch.uint8)[live], reference.view(torch.uint8)[live]
            ),
        )
        if fp8out:
            affected_stock = reference.float()[affected]
            stock_codes, stock_counts = reference.view(torch.uint8)[affected].unique(
                return_counts=True
            )
            candidate_codes, candidate_counts = out.view(torch.uint8)[affected].unique(
                return_counts=True
            )
            record.update(
                stock_affected_output_codes={
                    str(int(code)): int(count)
                    for code, count in zip(stock_codes, stock_counts)
                },
                candidate_affected_output_codes={
                    str(int(code)): int(count)
                    for code, count in zip(candidate_codes, candidate_counts)
                },
                stock_affected_output_values=affected_stock.unique().tolist(),
                stock_affected_boundary_only=bool(
                    (affected_stock.abs() == torch.finfo(fixtures.FP8).max).all()
                ),
            )
    root = Path(os.environ["CODEXA_REQ44_OUT"]) / os.environ["CODEXA_REQ44_PHASE"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{key}.json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    assert record["empty_bytes_exact"], record
    assert actual["reduce_native"] == expected["reduce_native"]
    for name, detail in metrics.items():
        assert detail["nan_mask_equal"] and detail["inf_mask_equal"], (
            key,
            name,
            detail,
        )
        if name != "segm_output_ptr":
            assert detail["bytes_exact"], (key, name, detail)
        else:
            torch.testing.assert_close(
                actual[name][partial_mask],
                expected[name][partial_mask],
                atol=0.015,
                rtol=0.01,
                equal_nan=nonfinite,
            )
    if nonfinite:
        assert record["stock_partial_nan"] > 0
        assert record["candidate_partial_nan"] == record["stock_partial_nan"]
        assert record["affected_output_elements"] > 0
        if record["output_format"] == "fp8-clamped":
            # Pinned B13 stock uses clamp(propagateNan=none). A NaN reaching
            # its reduce is saturated to +/-448; this does not waive any
            # producer, ownership, finite-V or future NaN-propagation contract.
            assert record["stock_nan"] == record["candidate_nan"] == 0
            assert record["stock_affected_boundary_only"]
            assert record["live_output_bytes_exact"]
            assert (
                record["stock_affected_output_codes"]
                == record["candidate_affected_output_codes"]
            )
        else:
            assert record["stock_nan"] > 0
            assert record["candidate_nan"] == record["stock_nan"]
        torch.testing.assert_close(
            out.float()[live], reference.float()[live], atol=0, rtol=0, equal_nan=True
        )
    else:
        assert (
            math.isfinite(record["relative_rms"]) and record["relative_rms"] <= 0.002
        ), record
        fixtures.parity(out, reference, live)
    fixtures.guards(f)
    certificate_guards(f)


def validate_finite(name, fmt):
    assert triton.__version__ == "3.9.0"
    f = fixtures.make_fixture(SPECS[name], 0, fmt)
    certificate_storage(f)
    publish(f, "valid")
    reference = launch(f, False)
    actual = launch(f, True)
    key = f"{name}_{fmt}"
    write_check(f, key + "_eager", actual, reference)
    for _ in range(2):
        launch(f, True, snapshot=False)
    torch.cuda.synchronize()
    fixtures.prelaunch(f)
    graph = torch.cuda.CUDAGraph()
    # The graph keeps certificate addresses fixed; contents change outside it.
    with torch.cuda.graph(graph):
        captured = launch(f, True, snapshot=False)
    call = f["call"]
    original_q = call["q"].clone()
    page = int(f["table_cpu"][1, 0])
    original_k, original_v = call["k"][page].clone(), call["v"][page].clone()
    original_sinks = None if call["sinks"] is None else call["sinks"].clone()
    try:
        for phase in PHASES:
            if phase == "changed_unknown":
                f["certificate"].zero_()
                call["q"].copy_((-original_q.float()).to(fixtures.FP8))
                call["k"][page].copy_((original_k.float() * 0.5).to(fixtures.FP8))
                call["v"][page].copy_((-original_v.float()).to(fixtures.FP8))
            elif phase == "restored_high_valid":
                f["certificate"].zero_()
                call["q"].copy_(original_q)
                call["k"][page].copy_(original_k)
                call["v"][page].copy_(original_v)
                if original_sinks is not None:
                    call["sinks"].fill_(64)
            f["q_storage_before"] = f["q_pool"].clone()
            policy = (
                "unknown"
                if phase == "changed_unknown"
                else "one-head-unknown" if phase == "one_head_unknown" else "valid"
            )
            publish(f, policy)
            reference = launch(f, False)
            call["out"].view(torch.uint8).fill_(0xA5)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            actual = {
                name: value.clone() if isinstance(value, torch.Tensor) else value
                for name, value in captured.items()
            } | {"output": call["out"].clone()}
            write_check(f, key + "_" + phase, actual, reference)
    finally:
        graph.reset()


def validate_nonfinite(field, tail):
    assert field in ("k", "v")
    f = fixtures.make_fixture(SPECS["edge-strided"], 1, "bf16")
    certificate_storage(f)
    call = f["call"]
    call["sinks"].fill_(64)
    row = 5 if tail else 4  # lengths65 and64; first full page or masked tail.
    length = f["lengths"][row]
    page = int(f["table_cpu"][row, (length - 1) // 64])
    token = 63 if tail and field == "v" else 0
    f["certificate"].zero_()
    call[field][page, token, 0, 0].fill_(float("nan"))
    publish(f, "valid")
    if field == "v":
        assert int(f["certificate"][page, 0]) == 0
    else:
        assert int(f["certificate"][page, 0]) == -1
    reference = launch(f, False)
    actual = launch(f, True)
    write_check(
        f,
        f"nonfinite_{field}_{'tail' if tail else 'full'}",
        actual,
        reference,
        nonfinite=True,
    )


def transition_plan(pattern, pages=32):
    """Use known alternating or long-run eligibility, starting each split high."""
    assert pattern in ("alternating", "zero-runs") and pages == 32
    return [
        8 if (j % 2 == 0 if pattern == "alternating" else j % 16 == 0) else -8
        for j in range(pages)
    ]


def validate_transitions(pattern, fmt):
    """Replay changing certificates across eager/demand and wasted-V transitions."""
    spec = fixtures.Spec("transport-transitions", 168, 1, 2048, 2048, 256)
    f = fixtures.make_fixture(spec, 0, fmt)
    certificate_storage(f)
    call = f["call"]
    call["q"].fill_(1)
    f["q_storage_before"] = f["q_pool"].clone()
    call["sinks"].fill_(64)
    values = transition_plan(pattern)
    for column, value in enumerate(values):
        page = int(f["table_cpu"][0, column])
        call["k"][page].fill_(value)
    publish(f, "valid")
    launch(f, True)
    launch(f, True, snapshot=False)
    torch.cuda.synchronize()
    fixtures.prelaunch(f)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = launch(f, True, snapshot=False)
    try:
        for policy in ("valid", "unknown"):
            publish(f, policy)
            reference = launch(f, False)
            call["out"].view(torch.uint8).fill_(0xA5)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            actual = {
                name: value.clone() if isinstance(value, torch.Tensor) else value
                for name, value in captured.items()
            } | {"output": call["out"].clone()}
            write_check(f, f"transitions_{pattern}_{fmt}_{policy}", actual, reference)
    finally:
        graph.reset()
