# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU oracle and shape report for the proposed gpt-oss TP2 port.

No kernel exists here, so there are no benchmark candidates or timing claims.
This intentionally avoids aiter/FlyDSL imports and run_perftest: this
contract is CPU-only. A device implementation must add the ordinary op-test
candidate loop and a torch reference before it can be enabled.

The miniature arithmetic oracle uses Python math, explicitly named FP32/BF16
stores, and finite E4M3FN rounding. It does not model WMMA accumulation,
Triton's reciprocal lowering, FP8 overflow, or shuffled physical weight layouts.
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path


def load_recipe():
    """Load the metadata file without initializing the device-aware package."""
    path = Path(__file__).resolve().parents[1] / (
        "aiter/ops/flydsl/kernels/mega_moe_gfx1250/gpt_oss_tp_recipe.py"
    )
    name = "_gpt_oss_tp2_recipe_cpu"
    if name in sys.modules:
        return sys.modules[name].GptOssTP2Recipe
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module.GptOssTP2Recipe


def selected_topk(logits, topk=4):
    """Distinct-logit oracle; device tie ordering requires a paired check against the stock gluon path."""
    if not 0 < topk <= len(logits) or not all(math.isfinite(x) for x in logits):
        raise ValueError("finite logits and a valid topk are required")
    ids = sorted(range(len(logits)), key=lambda e: (-logits[e], e))[:topk]
    maximum = max(logits[e] for e in ids)
    exps = [math.exp(logits[e] - maximum) for e in ids]
    total = sum(exps)
    return ids, [x / total for x in exps]


def route_histogram(ids, experts=128, valid_rows=None):
    valid_rows = len(ids) if valid_rows is None else valid_rows
    if type(valid_rows) is not int or not 0 <= valid_rows <= len(ids):
        raise ValueError("invalid live-row count")
    counts = [0] * experts
    for row in ids[:valid_rows]:
        if len(row) != 4 or len(set(row)) != 4:
            raise ValueError("each live row must select four distinct experts")
        for expert in row:
            if type(expert) is not int or not 0 <= expert < experts:
                raise ValueError("expert id out of range")
            counts[expert] += 1
    return counts


def work_report(counts, tile_rows=32, n_tiles=23):
    if tile_rows <= 0 or n_tiles <= 0 or any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("nonnegative counts and positive tiles are required")
    tiles = [(x + tile_rows - 1) // tile_rows for x in counts]
    return {
        "routes": sum(counts),
        "active_experts": sum(x > 0 for x in counts),
        "row_tiles": sum(tiles),
        "padded_rows": sum(tiles) * tile_rows,
        "useful_row_fraction": sum(counts) / (sum(tiles) * tile_rows) if sum(tiles) else 1.0,
        "workgroups": sum(tiles) * n_tiles,
        "largest_expert_row_tiles": max(tiles, default=0),
    }


def swiglu_oai(gate, up, alpha=1.702, limit=7.0):
    gate = min(gate, limit)  # Negative gates are deliberately not clamped.
    up = max(-limit, min(up, limit))
    z = alpha * gate
    sigmoid = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
    return gate * sigmoid * (up + 1)


def interleave_gate_up(gate, up, padded):
    if len(gate) != len(up) or padded < len(gate):
        raise ValueError("gate/up lengths or padded extent are invalid")
    pairs = list(zip(gate, up)) + [(0.0, 0.0)] * (padded - len(gate))
    return [x for pair in pairs for x in pair]


def decode_mxfp4(byte, scale_e8m0=127):
    """Two E2M1 values, low nibble first; logical pre-shuffle oracle only."""
    if type(byte) is not int or not 0 <= byte <= 255 or not 0 <= scale_e8m0 < 255:
        raise ValueError("invalid MXFP4 byte or finite E8M0 scale")
    scale = 2.0 ** (scale_e8m0 - 127)
    magnitudes = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    return tuple((-1 if n & 8 else 1) * magnitudes[n & 7] * scale for n in (byte & 15, byte >> 4))


def _positive_e4m3(code):
    exponent, mantissa = code >> 3, code & 7
    return mantissa * 2.0 ** -9 if exponent == 0 else (1 + mantissa / 8) * 2.0 ** (exponent - 7)


_FP8_FINITE = tuple(_positive_e4m3(code) for code in range(127))


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def bf16(value):
    """Nearest-even BF16 store from finite FP32; no GPU instruction assumed."""
    if not math.isfinite(value):
        raise ValueError("finite BF16 fixture required")
    bits = struct.unpack("I", struct.pack("f", value))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("f", struct.pack("I", rounded))[0]


def combine_stock_routes(routes, weights):
    """G2 weights before BF16 slot stores; FP32 four-slot sum then BF16."""
    if len(routes) != 4 or len(weights) != 4 or len({len(row) for row in routes}) != 1:
        raise ValueError("four equally sized route rows required")
    out = []
    for h in range(len(routes[0])):
        total = 0.0
        for row, weight in zip(routes, weights):
            total = f32(total + bf16(f32(row[h] * weight)))
        out.append(bf16(total))
    return out


def static_fp8(value, scale):
    """Quantize/dequantize with one scalar and nearest-even finite E4M3FN."""
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(value):
        raise ValueError("finite value and positive finite scale required")
    # Calibration tensors and the division are FP32, including at FP8 ties.
    scale = f32(scale)
    q = abs(f32(f32(value) / scale))
    if q > 448:
        raise ValueError("oracle does not define FP8 overflow behavior")
    code = min(range(127), key=lambda i: (abs(_FP8_FINITE[i] - q), i & 1))
    return f32(math.copysign(_FP8_FINITE[code] * scale, value))


def expert_partial(x, gate, up, down, gate_bias, up_bias, down_bias,
                   rank, a13_scale=1.0, a2_scale=1.0):
    """One expert, global logical I split evenly across two TP ranks.

    gate/up: [Iglobal,H], down: [H,Iglobal]. Weights supplied to this oracle
    are already decoded. The output remains TP-partial; the caller weights
    each route, sums four slots, then performs TP all-reduce.
    """
    intermediate = len(gate)
    if rank not in (0, 1) or intermediate % 2:
        raise ValueError("TP2 requires an even global intermediate extent")
    if (len(up) != intermediate or len(gate_bias) != intermediate
            or len(up_bias) != intermediate or len(down_bias) != len(down)
            or any(len(row) != len(x) for row in gate + up)
            or any(len(row) != intermediate for row in down)):
        raise ValueError("logical expert operands have inconsistent shapes")
    xq = [static_fp8(v, a13_scale) for v in x]
    start = rank * (intermediate // 2)
    stop = start + intermediate // 2
    activation = []
    for j in range(start, stop):
        g = sum(a * w for a, w in zip(xq, gate[j])) + gate_bias[j]
        u = sum(a * w for a, w in zip(xq, up[j])) + up_bias[j]
        activation.append(static_fp8(swiglu_oai(g, u), a2_scale))
    return [sum(down[h][j] * activation[j - start] for j in range(start, stop))
            + (down_bias[h] if rank == 0 else 0.0) for h in range(len(down))]


def rms_real_features(values, weights, real_hidden, eps=1e-5):
    if not 0 < real_hidden <= len(values) or len(weights) < real_hidden:
        raise ValueError("invalid live hidden extent")
    real = values[:real_hidden]
    inverse = 1 / math.sqrt(sum(x * x for x in real) / real_hidden + eps)
    return [x * inverse * w for x, w in zip(real, weights[:real_hidden])]


def main():
    recipe = load_recipe()()
    profiles = {}
    for active in (128, 87, 4):
        counts = [672 // active + (e < 672 % active) if e < active else 0 for e in range(128)]
        profiles[str(active)] = {"fc1": work_report(counts, 32, 23), "fc2": work_report(counts, 16, 12)}
    print(json.dumps({"recipe": recipe.manifest(), "synthetic_histograms": profiles,
                      "performance_measured": False}, indent=2))


if __name__ == "__main__":
    main()
