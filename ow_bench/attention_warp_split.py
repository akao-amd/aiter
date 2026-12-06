"""BRIEF v1 + Amendment1: bounded native unit for two-warp split2 fusion."""

from contextlib import ExitStack
from dataclasses import replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import torch
import triton

from ow_bench import attention_page_layout_fixture as fixtures
from ow_bench.attention_warp_split_kernel import _kernel_attention_warp_split2


SPECS = {
    "edge-strided": fixtures.edge_specs()[0],
    "small-cancel": replace(
        fixtures.edge_specs()[2], name="small-cancel", slots=168, sink="bf16"
    ),
    "no-sinks": replace(fixtures.edge_specs()[1], name="no-sinks", slots=168),
    "primary": fixtures.PRIMARY,
}


def candidate(call):
    """Launch the bench shader at page64, H32/KV4/D64 and split2 only."""
    q, k, v, out = (call[name] for name in ("q", "k", "v", "out"))
    assert q.dtype == k.dtype == v.dtype == fixtures.FP8
    assert q.shape == out.shape and tuple(q.shape[1:]) == (32, 64)
    assert out.dtype in (fixtures.BF16, fixtures.FP8)
    assert q.stride(2) == out.stride(2) == 1
    assert tuple(k.shape[1:]) == tuple(v.shape[1:]) == (64, 4, 64)
    assert k.stride() == v.stride()
    assert k.stride(0) == 64 * k.stride(1) and k.stride()[2:] == (64, 1)
    assert k.stride(1) >= 256 and k.stride(1) % 16 == 0
    lengths, table = call["seqused_k"], call["block_table"]
    slots = lengths.numel()
    assert slots == 168 and q.shape[0] <= slots
    assert lengths.dtype in (torch.int32, torch.int64) and lengths.stride(0) == 1
    assert table.dtype == torch.int32 and table.shape[0] >= slots
    assert table.stride(1) == 1 and call["max_seqlen_q"] == 1
    assert call["equal_seqlen_q"] and call["causal"]
    assert call["window_size"] == (-1, -1) and call["softcap"] == 0
    compiled = _kernel_attention_warp_split2[(2, slots)](
        query_ptr=q,
        key_cache_ptr=k,
        value_cache_ptr=v,
        sink_ptr=call.get("sinks"),
        block_tables_ptr=table,
        seq_lens_ptr=lengths,
        scale=call["softmax_scale"],
        q_descale_ptr=call["q_descale"],
        k_descale_ptr=call["k_descale"],
        v_descale_ptr=call["v_descale"],
        num_query_heads=32,
        block_table_stride=table.stride(0),
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        stride_k_cache_0=k.stride(0),
        stride_k_cache_1=k.stride(1),
        stride_v_cache_0=v.stride(0),
        stride_v_cache_1=v.stride(1),
        NUM_SEGMENTS_PER_SEQ=2,
        USE_SINKS=call.get("sinks") is not None,
        IS_Q_FP8=True,
        output_ptr=out,
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        out_scale_ptr=call.get("output_scale"),
        NUM_OUTPUT_TOKENS=out.shape[0],
        num_warps=2,
        num_stages=3,
        waves_per_eu=2,
    )
    return compiled


def native_record(compiled, role):
    asm = compiled.asm["amdgcn"]
    digest = hashlib.sha256(asm.encode()).hexdigest()
    root = Path(os.environ["CODEXA_REQ34_OUT"]) / "native"
    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    assert all(suffix in compiled.asm for suffix in ("ttgir", "llir", "amdgcn"))
    if role != "stock-reduce":
        assert "ttir" in compiled.asm
    for suffix in (
        key for key in ("ttir", "ttgir", "llir", "amdgcn") if key in compiled.asm
    ):
        text = compiled.asm[suffix]
        path = root / f"{role}_{digest}.{suffix}"
        if path.exists():
            assert path.read_text() == text
        else:
            with path.open("x") as stream:
                stream.write(text)
        hashes[path.name] = hashlib.sha256(text.encode()).hexdigest()
    record = dict(
        role=role,
        name=compiled.name,
        warps=compiled.metadata.num_warps,
        stages=compiled.metadata.num_stages,
        shared=compiled.metadata.shared,
        vgpr=int(re.search(r"\.vgpr_count:\s+(\d+)", asm)[1]),
        private=int(re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", asm)[1]),
        artifacts=hashes,
    )
    assert record["private"] == 0
    if role == "candidate":
        assert record["warps"] == 2 and record["stages"] == 3
    return record


def stock(call):
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    records = []

    class Watch:
        def __init__(self, kernel, role):
            self.kernel, self.role = kernel, role

        def __getitem__(self, grid):
            launch = self.kernel[grid]

            def run(*pos, **kw):
                bound = dict(zip(self.kernel.arg_names, pos)) | kw
                if self.role == "stock-producer":
                    assert grid == (2, 168, 2) and bound["NUM_SEGMENTS_PER_SEQ"] == 2
                    assert bound["segm_output_ptr"].dtype == torch.float32
                    assert bound["IS_Q_FP8"] and bound["num_query_heads"] == 32
                compiled = launch(*pos, **kw)
                records.append(native_record(compiled, self.role))
                return compiled

            return run

    with ExitStack() as stack:
        for name, role in (
            ("kernel_unified_attention_decode_2h", "stock-producer"),
            ("_reduce_segments_kernel_gfx1250", "stock-reduce"),
        ):
            stack.enter_context(patch.object(ua, name, Watch(getattr(ua, name), role)))
        ua.unified_attention(**call)
    assert [r["role"] for r in records] == ["stock-producer", "stock-reduce"]
    return records


def diagnostic(key, state, actual, reference, native):
    active = state["seqused_k"][: actual.shape[0]] > 0
    empty_actual = actual.view(torch.uint8)[~active]
    empty_reference = reference.view(torch.uint8)[~active]
    record = dict(
        brief="v1 + Amendment1",
        key=key,
        active_rows=int(active.sum()),
        empty_rows=int((~active).sum()),
        empty_bytes_exact=torch.equal(empty_actual, empty_reference),
        empty_candidate_codes=torch.unique(empty_actual).cpu().tolist(),
        empty_stock_codes=torch.unique(empty_reference).cpu().tolist(),
        native=native,
        nomination_allowed=False,
    )
    if bool(active.any()):
        record.update(fixtures.relative(actual, reference, active))
    root = Path(os.environ["CODEXA_REQ34_OUT"]) / os.environ["CODEXA_REQ34_PHASE"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{key}.json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    # Write the failed identity and native evidence before any assertion.
    fixtures.parity(actual, reference, active)


def validate_case(name, fmt, bank):
    assert triton.__version__ == "3.9.0"
    f = fixtures.make_fixture(SPECS[name], bank, fmt)
    call = f["call"]
    graph = torch.cuda.CUDAGraph()
    key = f"{name}_{fmt}_b{bank}"
    try:
        stock_native = stock(call)
        reference = call["out"].clone()
        compiled = candidate(call)
        torch.cuda.synchronize()
        native = [*stock_native, native_record(compiled, "candidate")]
        diagnostic(key + "_eager", call, call["out"], reference, native)
        for _ in range(2):
            candidate(call)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            candidate(call)
        original_q = call["q"].clone()
        page = int(f["table_cpu"][1, 0])
        original_k, original_v = call["k"][page].clone(), call["v"][page].clone()
        for phase in ("original", "changed", "restored"):
            if phase == "changed":
                call["q"].copy_((-original_q.float()).to(fixtures.FP8))
                call["k"][page].copy_((original_k.float() * 0.5).to(fixtures.FP8))
                call["v"][page].copy_((-original_v.float()).to(fixtures.FP8))
            elif phase == "restored":
                call["q"].copy_(original_q)
                call["k"][page].copy_(original_k)
                call["v"][page].copy_(original_v)
            f["q_storage_before"] = f["q_pool"].clone()
            fixtures.prelaunch(f)
            stock(call)
            reference = call["out"].clone()
            call["out"].view(torch.uint8).fill_(0xA5)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            diagnostic(key + "_" + phase, call, call["out"], reference, native)
            fixtures.guards(f)
    finally:
        graph.reset()


def validate_unbacked(fmt, rows):
    assert triton.__version__ == "3.9.0"
    assert rows in (1, 8)
    spec = fixtures.Spec("unbacked", 168, 14, 2049, 2049, 2048, edges=True)
    f = fixtures.make_fixture(spec, 0, fmt)
    call = f["call"]
    # Provisioning already covers every mapped row. Only the logical Q/output
    # prefix changes; physical sibling rows stay as checked guard storage.
    call["seqused_k"][0] = call["seqused_k"][rows] = 65
    f["lengths"][0] = f["lengths"][rows] = 65
    fixtures.poison_tail(f, f["lengths"])
    fixtures.prelaunch(f)
    stock_native = stock(call)
    reference = call["out"][:rows].clone()
    call["out"].view(torch.uint8).fill_(0xA5)
    short = dict(call, q=call["q"][:rows], out=call["out"][:rows])
    compiled = candidate(short)
    torch.cuda.synchronize()
    diagnostic(
        f"unbacked_{fmt}_{rows}",
        short,
        short["out"],
        reference,
        [*stock_native, native_record(compiled, "candidate")],
    )
    assert bool((call["out"][rows:].view(torch.uint8) == 0xA5).all())
    fixtures.guards(f)
