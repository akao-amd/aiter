# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Witness actual top4 launch and retained B12 MoE features."""

import torch

from ow_bench.fc2_zero_weight_k_audit import LaunchAudit


class TopkReductionsAudit:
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
            assert kw["REPEATED_TOP4"] is self.enabled
            assert kw["num_warps"] == (1 if self.enabled else 8)
            assert kw["BLOCK_M"] == 1 and kw["BLOCK_N"] == 128
            assert kw["N_EXPTS_PAD"] == 128
            assert kw["N_EXPTS_ACT"] == kw["N_EXPTS_ACT_PAD"] == 4
            assert kw["SCORE_MODE"] == "softmax" and not kw["HAS_BIAS"]
            assert not kw["APPLY_RENORM"] and kw["ROUTED_SCALING"] == 1.0
            assert kw["Pop"] is None and not kw["WRITE_POP"]
            self.calls += 1
            self.logits_dtypes.add(str(pos[0].dtype))
            self.logits_strides.add(pos[0].stride())
            return launch(*pos, **kw)

        return checked

    def summary(self):
        assert self.calls > 0
        return dict(
            repeated_top4=self.enabled,
            topk_calls=self.calls,
            warps=1 if self.enabled else 8,
            logits_dtypes=sorted(self.logits_dtypes),
            logits_strides=sorted(self.logits_strides),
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
            self.token_counts.append(bound["num_tokens"])
            if bound["APPLY_SWIGLU"]:
                assert bound["X"].shape == (672, 2944)
                assert bound["X"].dtype == torch.float8_e4m3fn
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
