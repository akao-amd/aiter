# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Witness the public sorter launch without changing its configuration."""


class RoutingAudit:
    def __init__(self, kernel, expected, tokens=168):
        assert type(expected) is int and expected in (1, 2, 4, 8)
        self.kernel, self.expected, self.tokens = kernel, expected, tokens
        self.launches = 0
        self.observed = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            group = bound.get("EXPERTS_PER_PROGRAM", 1)
            assert type(group) is int and group == self.expected
            assert grid == (128 // group,)
            assert bound["n_tokens"] == self.tokens
            assert bound["num_warps"] == 8 and bound["num_stages"] == 1
            assert bound["waves_per_eu"] == 0
            assert bound["ExpertHist"].numel() == 128
            assert bound["TokenStart"].numel() == bound["TileStart"].numel() == 129
            assert (
                bound["ExptScal"].shape == bound["ExptIndx"].shape == (self.tokens, 4)
            )
            assert bound["BLOCK_TOKENS"] == 1 << (self.tokens - 1).bit_length()
            assert (
                bound["BLOCK_EXPERT_TILES"]
                == 1 << (((self.tokens + 15) // 16) - 1).bit_length()
            )
            assert bound["BLOCK_MAP"] == 1 << (bound["max_num_tiles"] - 1).bit_length()
            actual = dict(
                experts_per_program=group,
                grid=list(grid),
                tokens=self.tokens,
                num_warps=bound["num_warps"],
                num_stages=bound["num_stages"],
                waves_per_eu=bound["waves_per_eu"],
                block_tokens=bound["BLOCK_TOKENS"],
                block_expert_tiles=bound["BLOCK_EXPERT_TILES"],
                block_map=bound["BLOCK_MAP"],
            )
            if actual not in self.observed:
                self.observed.append(actual)
            self.launches += 1
            return launch(*pos, **kwargs)

        return checked

    def summary(self):
        assert self.launches > 0 and len(self.observed) == 1
        return dict(launches=self.launches, observed=self.observed)
