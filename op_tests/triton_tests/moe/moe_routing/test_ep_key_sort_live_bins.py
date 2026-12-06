# SPDX-License-Identifier: MIT
"""BRIEF v1 + Amendment1: public EP sort metadata, both modes and input forms."""

import importlib
import inspect
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


class ObservedMetadataLaunch:
    def __init__(self, original, rank, role, records):
        self.original, self.rank, self.role, self.records = (
            original,
            rank,
            role,
            records,
        )

    def __getitem__(self, grid):
        delegate = self.original[grid]

        def invoke(*args, **kwargs):
            names = self.original.arg_names
            bound = inspect.signature(self.original.fn).bind(
                *args, **{k: v for k, v in kwargs.items() if k in names}
            )
            bound.apply_defaults()
            constants = {
                n: bound.arguments[n]
                for i, n in enumerate(names)
                if i in self.original.constexprs
            }

            def serialize(value):
                if isinstance(value, torch.Tensor):
                    return dict(
                        dtype=str(value.dtype),
                        shape=list(value.shape),
                        stride=list(value.stride()),
                        storage_offset=value.storage_offset(),
                    )
                assert value is None or type(value) in (int, float, bool)
                return value

            self.records.append(
                dict(
                    binding=dict(
                        kernel=self.original.fn.__name__,
                        rank=self.rank,
                        role=self.role,
                        grid=list(grid),
                        constexpr=constants,
                        runtime={
                            n: serialize(v)
                            for n, v in bound.arguments.items()
                            if n not in constants
                        },
                        options={k: v for k, v in kwargs.items() if k not in names},
                    ),
                    calls=1,
                )
            )
            return delegate(*args, **kwargs)

        return invoke


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows", [None, 0, 1, 167, 168])
@pytest.mark.parametrize("pattern", ["random", "concentrated"])
def test_ep_metadata_exact(enabled, rank, dtype, rows, pattern):
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    weights, ids, expert_map, count, bufs = make_ep_sort_inputs(
        rank=rank, dtype=dtype, rows=rows, pattern=pattern
    )
    payloads = torch.tensor(
        [
            0,
            -2147483648,
            2139095040,
            -8388608,
            2143363909,
            2141266757,
            1065353216,
            -1082055867,
        ],
        dtype=torch.int32,
        device="cuda",
    ).view(torch.float32)
    weights.copy_(payloads.repeat(84).reshape(168, 4))
    records = []
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(route, "_GPT_OSS_EP_KEY_SORT_LIVE_BINS", enabled)
        )
        for name, role in (
            ("_ep_key_sort_live_bins_kernel", "live_bins"),
            ("_ep_gate_prep_scan_kernel", "prep"),
            ("_ep_scatter_atomic_expt_data_kernel", "scatter"),
        ):
            stack.enter_context(
                patch.object(
                    route,
                    name,
                    ObservedMetadataLaunch(getattr(route, name), rank, role, records),
                )
            )
        hist, gather, scatter, scal, valid, dst = route.ep_sort_routing(
            weights, ids.to(dtype), expert_map, 64, count, 168, 4, 672, bufs
        )
    assert {r["binding"]["role"] for r in records} == (
        {"live_bins"} if enabled else {"prep", "scatter"}
    )
    assert len(records) == (1 if enabled else 2)
    assert dst is None and bool((hist[64:] == 0).all())
    local = expert_map[ids].flatten()
    expected_valid = local >= 0
    if rows is not None:
        expected_valid &= torch.arange(168, device="cuda").repeat_interleave(4) < rows
    assert torch.equal(valid, expected_valid.int())
    expected_hist = torch.bincount(local[expected_valid].long(), minlength=64).int()
    assert torch.equal(hist[:64], expected_hist)
    raw = torch.cat((expected_hist.new_zeros(1), expected_hist.cumsum(0).int()))
    tiles = (expected_hist + 15) // 16
    padded = torch.cat((tiles.new_zeros(1), tiles.cumsum(0).int()))
    assert torch.equal(bufs[0], raw) and torch.equal(bufs[1], padded)
    n_live = int(raw[-1].item())
    live_gather = gather[:n_live].long()
    assert torch.equal(
        torch.sort(live_gather).values, torch.nonzero(expected_valid).flatten()
    )
    assert torch.equal(scatter[expected_valid].long(), torch.argsort(live_gather))
    assert torch.equal(
        scal[:n_live].view(torch.uint8),
        weights.flatten()[live_gather].view(torch.uint8),
    )
    assert bool((scatter[~expected_valid] == 0).all())
    for expert in range(64):
        begin, end = int(raw[expert]), int(raw[expert + 1])
        assert bool((local[live_gather[begin:end]] == expert).all())
        if enabled and end - begin > 1:
            assert bool(
                (live_gather[begin + 1 : end] > live_gather[begin : end - 1]).all()
            )
        for tile in range(int(tiles[expert])):
            assert int(bufs[2][int(padded[expert]) + tile]) == (tile << 16) + expert
    assert bool((bufs[2][int(padded[-1]) :] == -1).all())

    output = os.environ.get("EP_KEY_SORT_LIVE_BINS_METADATA_WITNESS_OUTPUT")
    if output:
        with Path(output).open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        brief="v1 + Amendment1",
                        status="pass",
                        enabled=enabled,
                        rank=rank,
                        ids_dtype=str(dtype),
                        pattern=pattern,
                        rows=rows,
                        launches=records,
                    )
                )
                + "\n"
            )


def make_ep_sort_inputs(
    device="cuda", *, rank=0, dtype=torch.int32, rows=168, pattern="random"
):
    route = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    logits = torch.randn((168, 128), device=device, dtype=torch.float32)
    if pattern == "concentrated":
        logits[:, :4] += 100
    vals, ids = torch.topk(logits, 4, dim=-1)
    weights = torch.softmax(vals, dim=-1)
    ids = ids.to(dtype)
    expert_map = torch.full((129,), -1, device=device, dtype=torch.int32)
    expert_map[rank * 64 : (rank + 1) * 64] = torch.arange(
        64, device=device, dtype=torch.int32
    )
    count = (
        None if rows is None else torch.tensor([rows], device=device, dtype=torch.int32)
    )
    bufs = route._compute_expt_data_internal(64, 672, 16, ids.device)
    return weights, ids, expert_map, count, bufs
