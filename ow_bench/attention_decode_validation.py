"""BRIEF.md v1 + Amendment1: shared poisoned decode edges and mapping lifecycle."""

from unittest.mock import patch

import torch
import triton

from ow_bench import attention_decode_sweep as sweep
from ow_bench.attention_bench_utils import make_large_case


def publish_edge_pages(call, lengths, mappings):
    """Restore live mappings before publishing lengths; poison absent entries."""
    table = call["block_table"]
    page_size = call["k"].shape[1]
    counts = torch.tensor(lengths, dtype=torch.int64, device=table.device)
    counts = triton.cdiv(counts, page_size)
    active = (
        torch.arange(table.shape[1], device=table.device)[None, :] < counts[:, None]
    )
    table[: len(lengths)].copy_(torch.where(active, mappings[: len(lengths)], -1))
    table[len(lengths) :].fill_(-1)


def make_edge_case(*args, page_mappings=None, **kwargs):
    """Poison absent pages and cross odd page counts during captured replay."""
    call, lengths = make_large_case(*args, **kwargs)
    if not kwargs.get("edges"):
        return call, lengths
    lengths[:] = [2049, 63, 65, 127, 129, 257, 1, 7]
    call["seqused_k"][: len(lengths)] = torch.tensor(
        lengths, dtype=call["seqused_k"].dtype, device=call["q"].device
    )
    # Page zero is a reserved NaN page. Valid page-zero mappings move to
    # an unused page between the low and high live cache regions.
    replacement = call["k"].shape[0] // 2
    table = call["block_table"]
    table.copy_(torch.where(table == 0, replacement, table))
    for name in ("k", "v"):
        call[name][replacement].copy_(call[name][0])
        call[name][0].view(torch.uint8).fill_(0x7F)
    mappings = table.clone()
    if page_mappings is not None:
        page_mappings["table"] = mappings
    publish_edge_pages(call, lengths, mappings)
    return call, lengths


def edge_correctness(
    ua,
    row,
    fp8,
    ref_paged_attn,
    *,
    use_sinks=True,
    seq_lens_dtype=torch.int64,
    padded_slots=160,
    steer=None,
):
    assert steer is not None
    row = dict(row, poison_partials=True)
    page_mappings = {}

    def make_case(*args, **kwargs):
        return make_edge_case(*args, page_mappings=page_mappings, **kwargs)

    def prepare_replay(call, lengths):
        publish_edge_pages(call, lengths, page_mappings["table"])

    with patch.object(sweep, "make_case", make_case), patch.object(
        sweep, "steer", steer
    ):
        result = sweep.graph_correctness(
            ua,
            row,
            fp8,
            ref_paged_attn,
            use_sinks=use_sinks,
            padded_slots=padded_slots,
            seq_lens_dtype=seq_lens_dtype,
            prepare_replay=prepare_replay,
        )
    result.update(
        absent_page_table_sentinel=-1,
        reserved_page_zero_nan=True,
        buffers_poisoned=True,
        partial_scratch_poisoned=True,
    )
    return result
