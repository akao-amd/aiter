# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Storage guards use CPU views so they can reject before a GPU launch."""

import importlib

import pytest
import torch


def tensors(alias=None, dtype=torch.float32):
    source = torch.ones((168, 2880), dtype=torch.bfloat16, device="cpu")
    output = torch.empty((168, 2944), dtype=torch.float8_e4m3fn, device="cpu")
    logits = torch.zeros((168, 128), dtype=dtype, device="cpu")
    scale = torch.tensor(0.03125, dtype=torch.float32, device="cpu")
    if alias == "source":
        output = (
            source.view(torch.float8_e4m3fn).flatten()[: 168 * 2944].view(168, 2944)
        )
    elif alias == "logits":
        logits = output.view(torch.float32).flatten()[: 168 * 128].view(168, 128)
    elif alias == "scale":
        scale = output.view(torch.float32).flatten()[0]
    elif alias in ("source_external", "source_external_offset"):
        # A distinct storage wrapper can still point into the source memory.
        offset = 1024 if alias == "source_external_offset" else 0
        raw = source.view(torch.uint8).numpy().reshape(-1)
        output = (
            torch.from_numpy(raw[offset : offset + 168 * 2944])
            .view(torch.float8_e4m3fn)
            .view(168, 2944)
        )
    elif alias == "source_disjoint":
        source_bytes, output_bytes = 168 * 2880 * 2, 168 * 2944
        backing = torch.ones(
            (source_bytes + output_bytes) // 2, dtype=torch.bfloat16, device="cpu"
        )
        source = backing[: 168 * 2880].view(168, 2880)
        output = backing.view(torch.float8_e4m3fn)[source_bytes:].view(168, 2944)
    return source, output, logits, scale


class FailLaunch:
    def __getitem__(self, grid):
        raise RuntimeError("Aliased output reached a kernel launch")


@pytest.mark.parametrize(
    "alias",
    [
        "source",
        "logits",
        "scale",
        "source_external",
        "source_external_offset",
        "source_disjoint",
    ],
)
def test_source_quant_rejects_storage_alias(alias, monkeypatch):
    module = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    architecture = importlib.import_module("aiter.ops.triton.utils._triton.arch_info")
    monkeypatch.setattr(architecture, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(module, "_topk", FailLaunch())
    source, output, logits, scale = tensors(alias)
    with pytest.raises(AssertionError, match="separate storage"):
        module.topk(logits, 4, source_quant=(source, scale, output))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_source_quant_accepts_separate_storage(dtype, monkeypatch):
    module = importlib.import_module("aiter.ops.triton.moe.moe_routing.topk")
    architecture = importlib.import_module("aiter.ops.triton.utils._triton.arch_info")
    calls = []

    class Capture:
        def __getitem__(self, grid):
            def call(*args, **kwargs):
                calls.append(kwargs)

            return call

    monkeypatch.setattr(architecture, "get_arch", lambda: "gfx1250")
    monkeypatch.setattr(module, "_topk", Capture())
    source, output, logits, scale = tensors(dtype=dtype)
    values, indices, bits = module.topk(logits, 4, source_quant=(source, scale, output))
    assert values.shape == indices.shape == (168, 4)
    assert bits.shape == [168, 128]
    assert len(calls) == 1
    assert calls[0]["QuantSource"] is source and calls[0]["QuantOut"] is output
    assert calls[0]["SOURCE_FP8_QUANT"] is True and calls[0]["QUANT_BLOCK_N"] == 4096
    assert calls[0]["num_warps"] == 8
