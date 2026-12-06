# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Witness source quantization, FP8 copy and retained ordinary B12 MoE launches."""

import torch

from ow_bench.fc2_zero_weight_k_audit import LaunchAudit


class TopkFP8GatherAudit:
    def __init__(self, kernel, enabled):
        self.kernel = kernel
        self.enabled = bool(enabled)
        self.calls = 0
        self.logits_dtypes = set()
        self.logits_strides = set()

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kw):
            assert grid == (168,)
            assert pos[0].shape == (168, 128)
            assert pos[0].dtype in (torch.float32, torch.bfloat16)
            assert pos[0].stride() in ((128, 1), (256, 1))
            assert kw.get("SOURCE_FP8_QUANT", False) is self.enabled
            assert kw["num_warps"] == 8
            assert kw["BLOCK_M"] == 1 and kw["BLOCK_N"] == 128
            assert kw["N_EXPTS_PAD"] == 128
            assert kw["N_EXPTS_ACT"] == kw["N_EXPTS_ACT_PAD"] == 4
            assert kw["SCORE_MODE"] == "softmax" and not kw["HAS_BIAS"]
            assert kw["APPLY_SOFTMAX"] and not kw["APPLY_RENORM"]
            assert kw["ROUTED_SCALING"] == 1.0
            assert kw["Pop"] is None and not kw["WRITE_POP"]
            if self.enabled:
                assert kw["QuantSource"].shape == (168, 2880)
                assert kw["QuantSource"].dtype == torch.bfloat16
                assert (
                    kw["QuantScale"].numel() == 1
                    and kw["QuantScale"].dtype == torch.float32
                )
                assert kw["QuantOut"].shape == (168, 2944)
                assert kw["QuantOut"].dtype == torch.float8_e4m3fn
                assert kw["QUANT_BLOCK_N"] == 4096
                assert kw["stride_quant_source"] == kw["quant_cols"] == 2880
                assert kw["stride_quant_out"] == kw["quant_width"] == 2944
                assert kw["quant_rows"] == 168
            self.calls += 1
            self.logits_dtypes.add(str(pos[0].dtype))
            self.logits_strides.add(pos[0].stride())
            return launch(*pos, **kw)

        return checked

    def summary(self):
        assert self.calls > 0
        return dict(
            source_fp8_quant=self.enabled,
            topk_calls=self.calls,
            warps=8,
            logits_dtypes=sorted(self.logits_dtypes),
            logits_strides=sorted(self.logits_strides),
            source_rows=168 if self.enabled else 0,
            source_width=2944 if self.enabled else 0,
        )


class MoEAudit(LaunchAudit):
    def __init__(self, kernel):
        super().__init__(
            kernel,
            dict(
                block_m=16,
                block_n=256,
                block_k=256,
                num_buffers=2,
                num_warps=4,
                waves_per_eu=0,
                row_tile_factor=1,
                weight_k_limit=1440,
            ),
        )
        self.raw_fc2 = []
        self.fc1_inputs = []
        self.token_counts = []

    def __getitem__(self, grid):
        launch = super().__getitem__(grid)

        def checked(*pos, **kw):
            bound = dict(zip(self.kernel.arg_names, pos)) | kw
            assert bound["GatherIndx"] is None
            assert bound["num_tokens"] == 672
            self.token_counts.append(bound["num_tokens"])
            if bound["APPLY_SWIGLU"]:
                assert (
                    bound["X"].shape == (672, 2944)
                    and bound["X"].dtype == torch.float8_e4m3fn
                )
                self.fc1_inputs.append(bound["X"])
            else:
                self.raw_fc2.append(bound["Y"])
            return launch(*pos, **kw)

        return checked

    def summary(self):
        return super().summary() | dict(
            num_tokens=sorted(set(self.token_counts)),
            fc1_input_shapes=sorted({tuple(x.shape) for x in self.fc1_inputs}),
            fc1_input_dtype=str(self.fc1_inputs[0].dtype),
            gather_present=False,
        )
