# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Audit actual B11zk launches and declared zero FC1 weight K bounds."""

from ow_bench.b8_audit import audit_flags


class LaunchAudit:
    fields = {
        "block_m": "BLOCK_M",
        "block_n": "BLOCK_N",
        "block_k": "BLOCK_K",
        "num_buffers": "NUM_BUFFERS",
        "num_warps": "num_warps",
        "waves_per_eu": "waves_per_eu",
        "row_tile_factor": "ROW_TILE_FACTOR",
        "weight_k_limit": "WEIGHT_K_LIMIT",
    }

    def __init__(self, kernel, expected):
        self.kernel = kernel
        self.expected = {key: expected[key] for key in self.fields}
        self.fc1_launches = self.fc2_launches = 0
        self.observed = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            features = audit_flags(bound)
            if bound["APPLY_SWIGLU"]:
                assert bound["ZERO_PAD_N"] and bound["grid_n"] == 23
                assert bound["N"] == 3072 and bound["K"] == 2944
                assert bound["stride_x_m"] == 2944 and bound["stride_y_m"] == 1536
                assert bound["stride_w_n"] == 24576 and bound["stride_w_e"] == 4718592
                actual = {key: bound[name] for key, name in self.fields.items()}
                assert actual == self.expected, (actual, self.expected)
                self.fc1_launches += 1
            else:
                assert bound["N"] == 2880 and bound["K"] == 1536
                assert not bound["ZERO_PAD_N"] and bound["WEIGHT_K_LIMIT"] == 1440
                assert bound["grid_n"] == 12
                assert (
                    bound["BLOCK_M"],
                    bound["BLOCK_N"],
                    bound["BLOCK_K"],
                    bound["NUM_BUFFERS"],
                    bound["num_warps"],
                    bound["ROW_TILE_FACTOR"],
                ) == (16, 256, 256, 2, 4, 1)
                self.fc2_launches += 1
            assert bound["num_tokens"] == 672
            assert grid == (bound["grid_m"] * bound["grid_n"],)
            actual = {key: bound[name] for key, name in self.fields.items()} | features
            actual.update(
                role="fc1" if bound["APPLY_SWIGLU"] else "fc2",
                N=bound["N"],
                K=bound["K"],
                weight_stride_n=bound["stride_w_n"],
                weight_stride_e=bound["stride_w_e"],
                activation_stride_m=bound["stride_x_m"],
            )
            if actual not in self.observed:
                self.observed.append(actual)
            return launch(*pos, **kwargs)

        return checked

    def summary(self):
        assert self.fc1_launches and self.fc2_launches
        return dict(
            fc1_launches=self.fc1_launches,
            fc2_launches=self.fc2_launches,
            observed_configs=self.observed,
        )
