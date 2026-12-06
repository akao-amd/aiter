"""BRIEF v1 + Amendment1: private fused-writer debit for the paired screen.

Uses the actual B14 SG writer plus the REQ40r1 ordered certificate clone.
Both arms overwrite the same last-token K/V bytes. Fixture-owned buffers
and a live owner flag are required; public-alias migration is absent.
"""

from contextlib import ExitStack
import hashlib
import importlib
import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import triton

SG_PIN = "f94a388e93527c917ab2e45a64e68b8f82b10c89"
SG_STOCK_SHA = "b50461acd6a5752c7ad307cb51d638926db2cb688b230303ee3c6b2e0a0d513d"


def slots_for_fixture(f):
    spec = f["spec"]
    assert all(
        type(x) is int
        for x in (spec.slots, spec.live, spec.context, spec.maximum, spec.pool_pages)
    )
    assert spec.slots == 168 and 0 < spec.live <= 168
    assert spec.context % 64 == 0 and spec.context >= 128
    assert spec.context <= spec.maximum and 0 < spec.pool_pages < 2**25
    table = f["table_cpu"]
    assert isinstance(table, np.ndarray) and table.dtype == np.int32
    assert table.shape == (192, (spec.maximum + 63) // 64)
    assert np.all((table >= 0) & (table < spec.pool_pages))
    assert f["lengths"] == [spec.context] * spec.live + [0] * (spec.slots - spec.live)
    pages = f["table_cpu"][: spec.live, (spec.context - 1) // 64].astype(np.int64)
    slots = pages * 64 + 63
    capacity = spec.pool_pages * 64
    assert 0 < capacity < 2**31 and len(np.unique(slots)) == spec.live
    assert np.all((slots > 0) & (slots < capacity))
    # Sink slot0 is never written or certified by this repeated writer.
    return slots


class Writer:
    """Retain one fixed QKV/slot mapping and debit both writer variants."""

    def __init__(self, f):
        self.f = f
        call, spec = f["call"], f["spec"]
        slots = slots_for_fixture(f)
        assert "certificate" in f and "ownership_enable" in f
        device = call["v"].device
        width = (32 + 2 * 4) * 64
        self.base = torch.full(
            (spec.live, width + 16), 0.125, dtype=torch.bfloat16, device=device
        )
        q, k, v = self.base[:, :width].split((32 * 64, 4 * 64, 4 * 64), dim=1)
        self.q, self.k, self.v = (
            q.view(spec.live, 32, 64),
            k.view(spec.live, 4, 64),
            v.view(spec.live, 4, 64),
        )
        self.q.fill_(1)
        pages = torch.tensor(slots // 64, dtype=torch.int64, device=device)
        self.k.copy_(
            call["k"].view(torch.uint8)[pages, 63].view(torch.float8_e4m3fn).bfloat16()
        )
        self.v.copy_(
            call["v"].view(torch.uint8)[pages, 63].view(torch.float8_e4m3fn).bfloat16()
        )
        self.mapping = torch.tensor(slots, dtype=torch.int64, device=device)
        self.positions = torch.arange(spec.live, dtype=torch.int64, device=device)
        self.cos_sin = torch.zeros((spec.live, 64), dtype=torch.float32, device=device)
        self.cos_sin[:, :32].fill_(1)
        self.scale = torch.ones((), dtype=torch.float32, device=device)
        self.stock = importlib.import_module(
            "sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache"
        )
        self.certified = importlib.import_module(
            "sglang.kernels.ops.attention._v_certificate_bench.kernels"
        )
        assert (
            hashlib.sha256(Path(self.stock.__file__).read_bytes()).hexdigest()
            == SG_STOCK_SHA
        )
        self.capacity = spec.pool_pages * 64
        self.slots = slots.tolist()
        self.bounds()

    def bounds(self):
        f, call = self.f, self.f["call"]
        assert self.slots == slots_for_fixture(f).tolist()
        assert (
            self.mapping.shape == (f["spec"].live,)
            and self.mapping.dtype == torch.int64
        )
        assert self.q.shape == (f["spec"].live, 32, 64)
        assert self.k.shape == self.v.shape == (f["spec"].live, 4, 64)
        assert self.q.dtype == self.k.dtype == self.v.dtype == torch.bfloat16
        assert (
            call["q"].dtype == call["k"].dtype == call["v"].dtype == torch.float8_e4m3fn
        )
        assert f["certificate"].shape == (f["spec"].pool_pages, 4)
        assert (
            f["certificate"].dtype == torch.int64 and f["certificate"].is_contiguous()
        )
        assert (
            f["ownership_enable"].shape == (1,)
            and f["ownership_enable"].dtype == torch.int32
        )
        for tensor in (
            self.base,
            self.mapping,
            self.positions,
            self.cos_sin,
            self.scale,
            call["q"],
            call["k"],
            call["v"],
            f["certificate"],
            f["ownership_enable"],
        ):
            assert tensor.device == call["v"].device
            assert all(s >= 0 for s in tensor.stride())
            last = tensor.storage_offset() + sum(
                (n - 1) * s for n, s in zip(tensor.shape, tensor.stride(), strict=True)
            )
            assert (
                last + 1
            ) * tensor.element_size() <= tensor.untyped_storage().nbytes()

    def launch(self, certify):
        assert type(certify) is bool
        self.bounds()
        captures = []
        originals = {
            name: getattr(self.stock, name)
            for name in (
                "_fused_qk_rope_reshape_and_cache_kernel",
                "_fused_qk_rope_cache_tiled_kernel",
            )
        }
        frame = self

        class Probe:
            def __init__(self, name):
                self.name = name

            def __getitem__(self, grid):
                def run(*args, **kwargs):
                    warps = kwargs.pop("num_warps")
                    original = originals[self.name]
                    values = dict(
                        inspect.signature(original.fn)
                        .bind_partial(*args, **kwargs)
                        .arguments
                    )
                    tiled = self.name == "_fused_qk_rope_cache_tiled_kernel"
                    expected = (
                        (triton.cdiv(frame.f["spec"].live, 4), 9)
                        if tiled
                        else (frame.f["spec"].live * 32, 1, 1)
                    )
                    assert tuple(grid) == expected and warps == (4 if tiled else 1)
                    assert values["T"] == frame.f["spec"].live
                    assert values["QH"] == 32 and values["KH"] == 4
                    assert values["HAVE_K_SCALE"] and values["HAVE_V_SCALE"]
                    if tiled:
                        assert values["BLOCK_T"] == 4 and values["HB"] == 4
                    target = original
                    if certify:
                        target = getattr(frame.certified, self.name + "_certificate")
                        values.update(
                            certificate_words_ptr=frame.f["certificate"],
                            certificate_enabled_ptr=frame.f["ownership_enable"],
                            CERTIFY=True,
                            CERT_CAPACITY=frame.capacity,
                            CERT_ORDERED=True,
                        )
                    compiled = target[grid](**values, num_warps=warps)
                    captures.append(
                        dict(
                            compiled=compiled,
                            grid=list(grid),
                            warps=warps,
                            certify=certify,
                            capacity=frame.capacity,
                            tokens=frame.f["spec"].live,
                            optional_FP8_Q=True,
                        )
                    )
                    return compiled

                return run

        with ExitStack() as stack:
            for name in originals:
                stack.enter_context(patch.object(self.stock, name, Probe(name)))
            self.stock.fused_qk_rope_reshape_and_cache(
                self.q,
                self.k,
                self.v,
                self.f["call"]["k"],
                self.f["call"]["v"],
                self.mapping,
                self.positions,
                self.cos_sin,
                self.scale,
                self.scale,
                is_neox=True,
                flash_layout=True,
                q_out=self.f["call"]["q"][: self.f["spec"].live],
                k_out=self.k,
                output_zeros=False,
            )
        assert len(captures) == 1
        return captures[0]

    def guards(self):
        assert bool((self.base[:, -16:] == 0.125).all())
        assert self.mapping.cpu().tolist() == self.slots
        assert bool((self.f["certificate"][0] != -1).all())
