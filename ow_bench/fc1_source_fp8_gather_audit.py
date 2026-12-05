# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Observe primary source-FP8 FC1 and retained B12 FC2 launches."""

import torch


class SourceGatherAudit:
    def __init__(self, kernel, enabled):
        self.kernel, self.enabled = kernel, bool(enabled)
        self.fc1 = self.fc2 = 0
        self.raw_fc2 = []
        self.features = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kwargs):
            b = dict(zip(self.kernel.arg_names, pos)) | kwargs
            source = b.get("SOURCE_FP8_GATHER", False)
            if b["APPLY_SWIGLU"]:
                assert source == self.enabled
                assert b["num_tokens"] == (168 if self.enabled else 672)
                assert b["N"] == 3072 and b["K"] == 2944
                assert b["X"].shape == (168 if self.enabled else 672, 2944)
                assert b["Y"].shape == (1, 672, 1536)
                assert b["X"].dtype == torch.float8_e4m3fn
                assert b["WEIGHT_K_LIMIT"] == 0
                assert all(
                    b[k]
                    for k in (
                        "SPARSE_ROW_WMMA",
                        "SPARSE_ROW_EPILOGUE",
                        "PACKED_EPILOGUE_STORE",
                        "ZERO_PAD_N",
                    )
                )
                assert tuple(
                    b[k]
                    for k in (
                        "BLOCK_M",
                        "BLOCK_N",
                        "BLOCK_K",
                        "NUM_BUFFERS",
                        "num_warps",
                        "ROW_TILE_FACTOR",
                        "grid_n",
                    )
                ) == (32, 128, 128, 3, 4, 2, 23)
                if self.enabled:
                    assert b["GatherIndx"].shape == (672,)
                    assert b["GatherIndx"].dtype in (torch.uint16, torch.int32)
                else:
                    assert b["GatherIndx"] is None
                self.fc1 += 1
            else:
                assert not source and b["GatherIndx"] is None
                assert b["WEIGHT_K_LIMIT"] == 1440 and not b["ZERO_PAD_N"]
                assert b["N"] == 2880 and b["K"] == 1536
                assert tuple(
                    b[k]
                    for k in (
                        "BLOCK_M",
                        "BLOCK_N",
                        "BLOCK_K",
                        "NUM_BUFFERS",
                        "num_warps",
                        "ROW_TILE_FACTOR",
                        "grid_n",
                    )
                ) == (16, 256, 256, 2, 4, 1, 12)
                self.fc2 += 1
                self.raw_fc2.append(b["Y"])
            assert grid == (b["grid_m"] * b["grid_n"],)
            feature = {
                k: b[k]
                for k in (
                    "N",
                    "K",
                    "num_tokens",
                    "BLOCK_M",
                    "BLOCK_N",
                    "BLOCK_K",
                    "NUM_BUFFERS",
                    "num_warps",
                    "ROW_TILE_FACTOR",
                    "ZERO_PAD_N",
                    "WEIGHT_K_LIMIT",
                    "SPARSE_ROW_WMMA",
                    "SPARSE_ROW_EPILOGUE",
                    "PACKED_EPILOGUE_STORE",
                )
            }
            feature["source_fp8_gather"] = source
            if feature not in self.features:
                self.features.append(feature)
            return launch(*pos, **kwargs)

        return checked

    def summary(self):
        assert self.fc1 > 0 and self.fc1 == self.fc2 and len(self.features) == 2
        return dict(
            source_fp8_gather=self.enabled,
            fc1=self.fc1,
            fc2=self.fc2,
            observed=self.features,
        )
