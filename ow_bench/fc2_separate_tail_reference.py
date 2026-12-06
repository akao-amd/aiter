# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Audit real FC1/full/tail launches against the archived B14 frontend."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch

from ow_bench import fc2_streamed_pair_x_common as gate
from ow_bench.fc2_streamed_pair_x_reference import reference
from ow_bench.fc2_streamed_pair_x_retained_audit import audit_flags


class LaunchAudit:
    def __init__(self, kernel, buffers, *, separate_tail=False):
        assert buffers == 3 and type(separate_tail) is bool
        self.kernel, self.buffers = kernel, buffers
        self.separate_tail = separate_tail
        self.records, self.raw_fc2, self.fc1_inputs = [], [], []
        self.full = None

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kw):
            bound = dict(zip(self.kernel.arg_names, pos)) | kw
            first = bool(bound["APPLY_SWIGLU"])
            offset = bound.get("FC2_N_TILE_OFFSET", 0)
            assert type(offset) is int
            assert bound["num_tokens"] == 672 and bound["grid_m"] == 162
            assert bound["N_EXPTS_ACT"] == 4 and bound["GatherIndx"] is None
            assert bound["PRESHUFFLED"] and bound["SWIZZLE_MX_SCALE"] == "GFX1250_SCALE"
            assert not bound["HAS_MX_OUT"] and not bound["EP_SCATTER"]
            assert grid == (bound["grid_m"] * bound["grid_n"],)
            assert bound["X"].dtype == torch.float8_e4m3fn
            assert bound["WEIGHT_N_LIMIT"] == (2880 if first else 0)
            assert bound["FC1_EPILOGUE_ROW8"] is first
            if first:
                assert not self.records and offset == 0
                retained = audit_flags(bound, fc1_buffers=self.buffers)
                assert bound["X"].shape == (672, 2944)
                assert bound["Y"].dtype == torch.float8_e4m3fn
                assert bound["B"].dtype == torch.float32 and bound["Gammas"] is None
                assert bound["WEIGHT_K_LIMIT"] == 0 and bound["grid_n"] == 23
                self.fc1_inputs.append(bound["X"])
                role, lo, hi = "fc1", 0, 3072
            else:
                assert bound["N"] == 2880 and bound["K"] == 1536
                assert bound["BLOCK_M"] == 16 and bound["BLOCK_K"] == 256
                assert bound["NUM_BUFFERS"] == 2 and bound["num_warps"] == 4
                assert bound["ROW_TILE_FACTOR"] == 1 and bound["WEIGHT_K_LIMIT"] == 1440
                assert not bound["ZERO_PAD_N"]
                assert all(
                    bound[n] is False
                    for n in (
                        "SPARSE_ROW_WMMA",
                        "SPARSE_ROW_EPILOGUE",
                        "PACKED_EPILOGUE_STORE",
                    )
                )
                assert bound["Y"].dtype == torch.bfloat16
                assert (bound["stride_y_m"], bound["stride_y_n"]) == (2880, 1)
                assert bound["B"].dtype == torch.float32
                assert all(
                    bound[n] is not None and bound[n].dtype == torch.int32
                    for n in ("ExptHist", "ExptOffs", "ExptOffsSum", "ExptData")
                )
                retained = {
                    n: False
                    for n in (
                        "SPARSE_ROW_WMMA",
                        "SPARSE_ROW_EPILOGUE",
                        "PACKED_EPILOGUE_STORE",
                    )
                }
                retained.update(
                    zero_pad_n=False, row_tile_factor=1, grid_n=bound["grid_n"]
                )
                if self.full is None:
                    assert len(self.records) == 1 and offset == 0
                    assert bound["BLOCK_N"] == 256
                    assert bound["grid_n"] == (11 if self.separate_tail else 12)
                    self.full = bound
                    self.raw_fc2.append(bound["Y"])
                    role = "fc2_full" if self.separate_tail else "fc2_stock"
                    lo, hi = 0, 2816 if self.separate_tail else 2880
                else:
                    assert self.separate_tail and len(self.records) == 2
                    assert (
                        offset == 44 and bound["BLOCK_N"] == 64 and bound["grid_n"] == 1
                    )
                    different = {"grid_n", "BLOCK_N", "FC2_N_TILE_OFFSET"}
                    assert bound.keys() == self.full.keys()
                    for name, value in bound.items():
                        if name not in different:
                            expected = self.full[name]
                            assert (
                                value is expected
                                if isinstance(value, torch.Tensor)
                                else value == expected
                            )
                    role, lo, hi = "fc2_tail", 2816, 2880
            self.records.append(
                dict(
                    role=role,
                    buffers=bound["NUM_BUFFERS"],
                    num_tokens=672,
                    n=bound["N"],
                    k=bound["K"],
                    block_m=bound["BLOCK_M"],
                    block_n=bound["BLOCK_N"],
                    block_k=bound["BLOCK_K"],
                    warps=bound["num_warps"],
                    grid_m=bound["grid_m"],
                    weight_k_limit=bound["WEIGHT_K_LIMIT"],
                    weight_n_limit=bound["WEIGHT_N_LIMIT"],
                    row8=bound["FC1_EPILOGUE_ROW8"],
                    separate_tail=bool(self.separate_tail and not first),
                    n_tile_offset=offset,
                    column_lo=lo,
                    column_hi=hi,
                    output_pointer=bound["Y"].data_ptr(),
                    gamma_dtype=(
                        str(bound["Gammas"].dtype)
                        if bound["Gammas"] is not None
                        else None
                    ),
                    **retained
                )
            )
            return launch(*pos, **kw)

        return checked

    def summary(self):
        roles = (
            ["fc1", "fc2_full", "fc2_tail"]
            if self.separate_tail
            else ["fc1", "fc2_stock"]
        )
        assert [r["role"] for r in self.records] == roles
        assert len(self.raw_fc2) == len(self.fc1_inputs) == 1
        return dict(
            logical_moe_calls=1,
            fc1_launches=1,
            fc2_launches=1 + int(self.separate_tail),
            fc2_full_launches=int(self.separate_tail),
            fc2_tail_launches=int(self.separate_tail),
            fc2_stock_launches=int(not self.separate_tail),
            zero_weight_k_1440_launches=1 + int(self.separate_tail),
            selected_fc1_buffers=3,
            selected_fc1_weight_n_bound=True,
            selected_fc1_row8=True,
            row8_fc1_launches=1,
            weight_n_2880_launches=1,
            retained_sparse_zero_fc1=True,
            selected_fc2_separate_n_tail=self.separate_tail,
            disjoint_full_tail_columns=self.separate_tail,
            shared_full_tail_inputs_output=self.separate_tail,
            records=self.records,
        )


@contextmanager
def selected(front, moe, route, separate_tail, *, original=False):
    assert type(separate_tail) is bool and (not original or not separate_tail)
    selected_moe = reference()[0] if original else moe
    _, _, quant = front._import_aiter_w4a8()
    fused_gather = front._FUSED_GATHER_QUANT
    with gate.b14_config(front, selected_moe, route), patch.object(
        front, "_FUSED_GATHER_QUANT", fused_gather
    ), patch.object(
        gate, "LaunchAudit", partial(LaunchAudit, separate_tail=separate_tail)
    ), patch.object(
        front, "_import_aiter_w4a8", lambda: (route, selected_moe.moe_gemm_a8w4, quant)
    ):
        if original:
            yield selected_moe
        else:
            with patch.object(moe, "_FC2_SEPARATE_N_TAIL", separate_tail):
                yield selected_moe


def call(
    front, moe, route, hidden, router, a13, a2, kwargs, separate_tail, *, original=False
):
    with selected(front, moe, route, separate_tail, original=original) as selected_moe:
        return gate.call_stages(
            front, selected_moe, route, hidden, router, a13, a2, kwargs, 3
        )
