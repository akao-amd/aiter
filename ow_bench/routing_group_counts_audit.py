# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Witness packed-count producer/consumer and unchanged ordinary B12 MoE."""

import triton
import torch

from ow_bench.fc2_zero_weight_k_audit import LaunchAudit


class RoutingGroupCountsAudit:
    def __init__(
        self,
        top_kernel,
        stock_sort_kernel,
        grouped_sort_kernel,
        mode,
        *,
        bitmap=False,
        reductions=False,
    ):
        assert type(mode) is int and mode in (0, 8, 32)
        self.top_kernel = top_kernel
        self.stock_sort_kernel = stock_sort_kernel
        self.grouped_sort_kernel = grouped_sort_kernel
        assert type(bitmap) is bool
        assert type(reductions) is bool and (not reductions or bitmap)
        self.mode = mode
        self.bitmap = bitmap and bool(mode)
        self.reductions = reductions and self.bitmap and mode == 8
        self.topk_calls = 0
        self.sort_calls = 0
        self.logits_dtypes = set()
        self.logits_strides = set()
        self.count_buffers = []
        self.pending = None

    def top(self, grid):
        launch = self.top_kernel[grid]

        def checked(*pos, **kw):
            mode = self.mode
            assert grid == ((21 if mode == 8 else 9) if mode else 168,)
            assert pos[0].shape == (168, 128)
            assert pos[0].dtype in (torch.float32, torch.bfloat16)
            assert pos[0].stride() in ((128, 1), (256, 1))
            assert kw.get("GROUP_ROWS", 0) == mode
            assert kw.get("BITMAP_GROUP_COUNTS", False) is self.bitmap
            if not self.bitmap:
                assert "BITMAP_GROUP_COUNTS" not in kw
            assert kw.get("GROUPED_TOP4_REDUCTIONS", False) is self.reductions
            if not self.reductions:
                assert "GROUPED_TOP4_REDUCTIONS" not in kw
            assert kw["num_warps"] == 8
            assert kw["BLOCK_M"] == (mode or 1) and kw["BLOCK_N"] == 128
            assert kw["N_EXPTS_PAD"] == 128
            assert kw["N_EXPTS_ACT"] == kw["N_EXPTS_ACT_PAD"] == 4
            assert kw["SCORE_MODE"] == "softmax" and not kw["HAS_BIAS"]
            assert kw["APPLY_SOFTMAX"] and not kw["APPLY_RENORM"]
            assert kw["ROUTED_SCALING"] == 1.0
            assert kw["Pop"] is None and not kw["WRITE_POP"]
            assert self.pending is None
            if mode:
                count = kw["GroupCounts"]
                words = 16 if mode == 8 else 32
                assert count.shape == (triton.cdiv(168, mode), words)
                assert count.dtype == torch.uint32 and count.is_contiguous()
                assert count.device == pos[0].device and kw["stride_gc"] == words
                self.pending = count
                self.count_buffers.append(count)
            else:
                assert "GroupCounts" not in kw and "stride_gc" not in kw
            self.topk_calls += 1
            self.logits_dtypes.add(str(pos[0].dtype))
            self.logits_strides.add(pos[0].stride())
            return launch(*pos, **kw)

        return checked

    def sort(self, grid, *, grouped):
        assert grouped is bool(self.mode) and grid == (128,)
        kernel = self.grouped_sort_kernel if grouped else self.stock_sort_kernel
        launch = kernel[grid]

        def checked(*pos, **kw):
            assert kw["BLOCK_TOKENS"] == 256
            assert kw["BLOCK_EXPERT_TILES"] == 16
            assert kw["num_warps"] == 8 and kw["num_stages"] == 1
            assert pos[8] == 168
            if grouped:
                words = 16 if self.mode == 8 else 32
                assert self.pending is not None and kw["GroupCounts"] is self.pending
                assert kw["GROUP_ROWS"] == self.mode and kw["stride_gc"] == words
                assert kw["BLOCK_GROUPS"] == (32 if self.mode == 8 else 8)
                self.pending = None
            else:
                assert "GroupCounts" not in kw and self.pending is None
            self.sort_calls += 1
            return launch(*pos, **kw)

        return checked

    def summary(self):
        assert self.topk_calls == self.sort_calls > 0 and self.pending is None
        mode = self.mode
        return dict(
            group_rows=mode,
            bitmap_group_counts=self.bitmap,
            group8_reductions=self.reductions,
            topk_calls=self.topk_calls,
            sort_calls=self.sort_calls,
            warps=8,
            topk_grid=(21 if mode == 8 else 9) if mode else 168,
            topk_block_m=mode or 1,
            sort_grid=128,
            sort_kind="gluon_group_counts" if mode else "triton_stock",
            partial_shape=(
                [triton.cdiv(168, mode), 16 if mode == 8 else 32] if mode else []
            ),
            partial_dtype="torch.uint32" if mode else None,
            count_buffers=len(self.count_buffers),
            logits_dtypes=sorted(self.logits_dtypes),
            logits_strides=sorted(self.logits_strides),
        )


class TopLaunch:
    def __init__(self, audit):
        self.audit = audit

    def __getitem__(self, grid):
        return self.audit.top(grid)


class SortLaunch:
    def __init__(self, audit, grouped):
        self.audit = audit
        self.grouped = grouped

    def __getitem__(self, grid):
        return self.audit.sort(grid, grouped=self.grouped)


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
