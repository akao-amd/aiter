# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Opt-in gpt-oss static-FP8 MoE engine producing local TP partials.

Create only under the serving caller's explicit MoE flag, call prepare before
warmup/capture, and agree supports(rows) on every TP rank. Other graph keys use
the existing MoE path before a persistent launch begins.
"""

from .kernels.mega_moe_tp_1250.engine import GptOssMegaMoEEngine

__all__ = ["GptOssMegaMoEEngine"]
