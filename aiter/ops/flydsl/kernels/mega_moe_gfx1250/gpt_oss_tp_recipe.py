# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Metadata for a gpt-oss-120b TP2 MegaMoE port; no device dispatch.

The stock gluon path uses static per-tensor FP8 activation scales and all 128 experts on both
ranks. MegaMoEGfx1250's EP recipe cannot express that ownership or those scales.
Keep this contract separate until a bias-aware static-FP8 kernel is implemented.

Shape sources: sglang aiter_mxfp4_w4a8_moe.py; TP bias ownership: gpt_oss.py. The shader must normalize only the
2880 real hidden features even if its weight storage is padded to 3072.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TensorContract:
    shape: tuple[int, ...]
    dtype: str
    layout: str


@dataclass(frozen=True)
class GptOssTP2Recipe:
    """A graph bucket's logical operands, not an enabled kernel recipe.

    ``rows`` are replicated on the two TP ranks. ``valid_rows`` is a CPU
    harness bound; a device implementation must read a device-side count to
    handle graph padding without reading that count back on the host.
    ``a13_scale`` and ``a2_scale`` describe scalar positive calibration values;
    device adapters must bind the original tensors, not materialize host values
    inside graph replay. Weight shapes precede moe_shuffle_weight/scale.
    """

    rank: int = 0
    rows: int = 168
    valid_rows: int | None = None
    a13_scale: float = 1.0
    a2_scale: float = 1.0
    alpha: float = 1.702
    clamp_limit: float = 7.0

    def __post_init__(self):
        for name in ("rank", "rows"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if self.rank not in (0, 1):
            raise ValueError("gpt-oss TP2 rank must be 0 or 1")
        if self.rows < 0:
            raise ValueError("rows must be non-negative")
        if self.valid_rows is None:
            object.__setattr__(self, "valid_rows", self.rows)
        if type(self.valid_rows) is not int:
            raise TypeError("valid_rows must be an integer")
        if not 0 <= self.valid_rows <= self.rows:
            raise ValueError("valid_rows must lie within the graph bucket")
        for name in ("a13_scale", "a2_scale", "alpha", "clamp_limit"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @property
    def hidden(self) -> int:
        return 2880

    @property
    def storage_hidden(self) -> int:
        return 3072

    @property
    def stock_fc1_k(self) -> int:
        return 2944

    @property
    def intermediate(self) -> int:
        return 1440

    @property
    def storage_intermediate(self) -> int:
        return 1536

    @property
    def experts(self) -> int:
        return 128

    @property
    def topk(self) -> int:
        return 4

    @property
    def intermediate_slice(self) -> tuple[int, int]:
        start = self.rank * self.intermediate
        return start, start + self.intermediate

    @property
    def down_bias_owner(self) -> bool:
        return self.rank == 0

    def tensors(self) -> dict[str, TensorContract]:
        """Logical shapes; shuffled byte layout is a separate binding contract."""
        E, H, I = self.experts, self.storage_hidden, self.storage_intermediate
        return {
            "input": TensorContract((self.rows, self.hidden), "bf16", "row_major"),
            "router_logits": TensorContract((self.rows, E), "bf16", "row_major_selection_in_fp32"),
            "topk_ids": TensorContract((self.rows, self.topk), "int32", "row_major"),
            "topk_weights": TensorContract((self.rows, self.topk), "fp32", "row_major"),
            "w13": TensorContract(
                (E, 2 * I, H // 2), "mxfp4_bytes", "gate_then_up_before_moe_shuffle_gu_interleave"
            ),
            "w13_scale": TensorContract((E, 2 * I, H // 32), "e8m0", "logical_per_1x32_k"),
            "w13_bias": TensorContract((E, 2 * I), "fp32", "gate_up_interleaved"),
            "w2": TensorContract((E, H, I // 2), "mxfp4_bytes", "logical_e_n_k_packed"),
            "w2_scale": TensorContract((E, H, I // 32), "e8m0", "logical_per_1x32_k"),
            "w2_bias": TensorContract((E, H), "fp32", "rank0_only"),
            "a13_scale": TensorContract((1,), "fp32", "static_per_tensor"),
            "a2_scale": TensorContract((1,), "fp32", "static_per_tensor"),
            "output": TensorContract((self.rows, self.hidden), "bf16", "tp_partial"),
        }

    def binding_plan(self) -> dict:
        """Proposed edits to the unmerged TP1250 base; never launch this plan."""
        return {
            "allocation_hidden": self.storage_hidden,
            "allocation_intermediate": self.storage_intermediate,
            "live_hidden": self.hidden,
            "live_intermediate": self.intermediate,
            "compute_fc1_k": self.stock_fc1_k,
            "scalar_scale_before_expert_bias": True,
            "a_operand_scale": "constant E8M0=127 plus original static scalar after accumulation",
            "g1_quant": "FP8(activation/a2_scale); no per-32 amax",
            "g2_store": "BF16((acc*a2_scale+bias2)*route_weight) before four-slot combine",
            "source_rs_edits": "sum already-weighted slots; do not multiply route weights again",
            "routed_a_is_fp4": False,
            "has_bias": True,
            "shared_tile_builder": "stock build_gemm_a8w4_tdm_task with explicit_tile/a_ready",
            "shared_tile_has_bias": 2,
            "shared_tile_bias_dtype": "fp32",
            "tp_wire": "bf16",
            "disable_quantized_output_and_tp_wire": ("g2_q8", "rs_q8", "y_q8"),
            "input_ownership": "all rows already replicated; forward_ar bypasses AG",
            "first_integration_mode": "add TP-partial output mode and retain existing TP2 Lamport AR+RMS",
            "graph_rows": "device valid_rows; inactive routes skipped and outputs overwritten",
            "first_compile_candidate": {
                "cta_per_cu": 1,
                "g1": {"tile_m": 16, "tile_n": 256, "tile_k": 128, "num_buffers": 2},
                "g2": {"tile_m": 16, "tile_n": 512, "tile_k": 128, "num_buffers": 2},
                "dyn": True,
                "df0": False,
                "df1": True,
                "df2": False,
                "local_hist": False,
                "b_first": True,
            },
            "candidate_is_validated": False,
            "required_tail_edits": (
                "separate transport/storage pitch from live GEMM K/N bounds",
                "mask FC1 gate/up tail and FC2 K at 1440 without extra weight streams",
                "slice Y to 2880 before residual and plain RMSNorm over real features",
            ),
        }

    def manifest(self) -> dict:
        """Serialize assumptions and bounds without importing torch or FlyDSL."""
        return {
            "kernel_implemented": False,
            "model": "gpt-oss-120b",
            "arch": "gfx1250",
            "primary_port_base": {
                "ref": "origin/binding_mega_moe_tp_gfx1250_up1109",
                "commit": "fd9419597ad5b6b45370aa137552375aa9cd2219",
                "path": "aiter/ops/flydsl/kernels/mega_moe_tp_1250",
                "entrypoint": "MegaMoeTP1250Engine.forward_ar",
                "source_routed_activation": "mxfp4",
                "source_has_expert_bias": False,
                "source_arena_max_local_tokens": (self.rows + 1) // 2,
                "source_ar_bucket_rows": (self.rows + 1) // 2 * 2,
                "source_requires_even_ar_rows": True,
                "source_shape_gate": "H % 512 == 0; Ip % 64 == 0",
                "padded_shape": {"H": self.storage_hidden, "Ip": self.storage_intermediate},
            },
            "parallelism": "tp2_replicated_rows_and_experts",
            "source_tuning_cus": 256,
            "resident_ctas": None,
            "resident_grid_policy": "measure occupancy in driver-reported units; no launch enabled",
            "reviewed_resource_gate": {
                "source_c168_cta_per_reported_unit": 3,
                "source_c168_resident_ctas_required": 288,
                "source_vgpr_upper_bound": 341,
                "source_lds_bytes_per_unit": 327680,
                "source_lds_bytes_per_cta_upper_bound": 327680 // 3,
                "a8_port": "A-tile payload doubles from A4; recompute complete LDS/VGPR usage",
                "admission": "compiled resources and runtime occupancy must prove all CTAs resident",
                "first_compile_candidate_cta_factor": 1,
            },
            "streaming_hint_separate_savings_credited": False,
            "config": asdict(self),
            "experts_per_rank": self.experts,
            "intermediate_slice": self.intermediate_slice,
            "stock_fc1": {"m": self.rows * self.topk, "n": 2 * self.storage_intermediate, "k": self.stock_fc1_k},
            "stock_fc2": {"m": self.rows * self.topk, "n": self.hidden, "k": self.storage_intermediate},
            "norm_features": self.hidden,
            "down_bias_owner": self.down_bias_owner,
            "zero_weight_and_bias_tail": True,
            "padded_weight_scale_e8m0": 127,
            "weight_binding_layout": "reuse the stock moe_shuffle_weight/scale GU-interleaved storage",
            "apply_router_weight_on_input": False,
            "route_weights": "softmax_over_selected_logits",
            "activation": "min(g,L)*sigmoid(alpha*min(g,L))*(clamp(u,-L,L)+1)",
            "tensors": {name: asdict(tensor) for name, tensor in self.tensors().items()},
            "binding_plan": self.binding_plan(),
            "stages": (
                "router",
                "topk_route_gather_static_fp8",
                "fc1_bias_swiglu_static_fp8",
                "fc2_bias_weighted_slots",
                "combine_then_existing_lamport_ar_rmsnorm",
            ),
            "port_blockers": (
                "primary TP1250 base hardwires routed a_is_fp4=1 and has_bias=0",
                "primary TP1250 base needs static FP8 input/epilogue and rank0 down bias ABI",
                "primary TP1250 base applies route weights after BF16 G2 stores; the stock path applies before",
                "primary TP1250 base has no device valid-row bound or residual/RMS epilogue",
                "merged MegaMoeTP engine is gfx950-only and has no expert bias arguments",
                "MegaMoEGfx1250 world_size=2 partitions experts rather than intermediate",
                "S1F requires fp4 dispatch and rejects either expert bias",
                "MXFP8 group activation scales do not preserve the stock static FP8 rounding",
                "resident grid and peer visibility require validation on the target partition mode",
                "source 256-CU tuning and 8-XCC producer placement require partition retuning",
            ),
        }
