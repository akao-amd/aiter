# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Audit fixed-K FC2 modes at actual public-wrapper launches."""


class LaunchAudit:
    fields = {
        "block_m": "BLOCK_M",
        "block_n": "BLOCK_N",
        "block_k": "BLOCK_K",
        "num_buffers": "NUM_BUFFERS",
        "num_warps": "num_warps",
        "waves_per_eu": "waves_per_eu",
        "row_tile_factor": "ROW_TILE_FACTOR",
    }

    def __init__(self, kernel, mode=0, expected_configs=None):
        self.kernel = kernel
        self.mode = mode
        self.expected_configs = expected_configs
        self.observed = {"fc1": [], "fc2": []}
        self.launches = {"fc1": 0, "fc2": 0}
        self.enabled_launches = {"fc1": 0, "fc2": 0}

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*args, **kwargs):
            bound = dict(zip(self.kernel.arg_names, args)) | kwargs
            projection = "fc1" if bound["APPLY_SWIGLU"] else "fc2"
            eligible = projection == "fc2" and bound["X"].shape[0] == 672
            expected = self.mode if eligible else 0
            assert bound["STATIC_K_ITERS"] == (6 if expected else 0), (
                projection,
                expected,
            )
            assert bound["K_LOOP_UNROLL"] == (5 if expected == 2 else 1), (
                projection,
                expected,
            )
            actual = {key: bound[name] for key, name in self.fields.items()}
            actual.update(
                static_k_iters=bound["STATIC_K_ITERS"],
                k_loop_unroll=bound["K_LOOP_UNROLL"],
                n=bound["N"],
                k=bound["K"],
                grid_n=bound["grid_n"],
                total_grid=grid[0],
            )
            assert (
                bound["grid_n"]
                == (bound["N"] + bound["BLOCK_N"] - 1) // bound["BLOCK_N"]
            )
            assert grid == (bound["grid_m"] * bound["grid_n"],)
            if self.expected_configs is not None:
                config = {key: actual[key] for key in self.fields}
                assert config == self.expected_configs[projection], (projection, config)
            if expected:
                assert (bound["N"], bound["K"]) == (2880, 1536)
                assert tuple(
                    bound[key]
                    for key in (
                        "BLOCK_M",
                        "BLOCK_N",
                        "BLOCK_K",
                        "NUM_BUFFERS",
                        "num_warps",
                        "ROW_TILE_FACTOR",
                    )
                ) == (16, 256, 256, 2, 4, 1)
                assert not bound["EP_SCATTER"] and not bound["HAS_MX_OUT"]
            self.launches[projection] += 1
            self.enabled_launches[projection] += int(bool(expected))
            if actual not in self.observed[projection]:
                self.observed[projection].append(actual)
            return launch(*args, **kwargs)

        return checked

    def summary(self, full=True):
        assert self.launches["fc1"] > 0
        if full:
            assert self.launches["fc2"] > 0
        return dict(
            launches=self.launches,
            enabled_launches=self.enabled_launches,
            observed_configs=self.observed,
        )


def effective_config(config, paired=False):
    """Resolve the public wrapper's c168 paired-row transformation."""
    resolved = {
        key: config[key] for key in LaunchAudit.fields if key != "row_tile_factor"
    }
    resolved["row_tile_factor"] = 1
    if paired:
        tiles = config["up_row_tiles"]
        resolved.update(
            block_n=tiles["block_n"],
            block_k=tiles["block_k"],
            num_buffers=min(
                tiles["num_buffers"], (2944 + tiles["block_k"] - 1) // tiles["block_k"]
            ),
            row_tile_factor=tiles["factor"],
        )
        resolved["block_m"] *= resolved["row_tile_factor"]
    return resolved
