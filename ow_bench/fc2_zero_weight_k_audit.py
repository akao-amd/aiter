# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Audit actual B8 launches and declared zero FC2 weight K bounds."""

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
        self.long_k_tile = expected.get("long_k_tile")
        self.fc1_launches = self.fc2_launches = 0
        self.observed = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            features = audit_flags(bound)
            if bound["APPLY_SWIGLU"]:
                assert bound["ZERO_PAD_N"] and bound["WEIGHT_K_LIMIT"] == 0
                assert bound["N"] == 3072 and bound["K"] == 2944
                self.fc1_launches += 1
            else:
                assert bound["N"] == 2880 and bound["K"] == 1536
                assert not bound["ZERO_PAD_N"] and bound["grid_n"] == 12
                actual = {key: bound[name] for key, name in self.fields.items()}
                assert actual == self.expected, (actual, self.expected)
                self.fc2_launches += 1
            assert bound["num_tokens"] == 672
            assert grid == (bound["grid_m"] * bound["grid_n"],)
            actual = {key: bound[name] for key, name in self.fields.items()} | features
            if self.long_k_tile is not None:
                actual["long_k_tile"] = (
                    not bound["APPLY_SWIGLU"]
                    and bound["BLOCK_K"] == 512
                    and bound["NUM_BUFFERS"] == 1
                )
                assert actual["long_k_tile"] == bool(
                    self.long_k_tile and not bound["APPLY_SWIGLU"]
                )
            actual.update(
                role="fc1" if bound["APPLY_SWIGLU"] else "fc2",
                N=bound["N"],
                K=bound["K"],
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
