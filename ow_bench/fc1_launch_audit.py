# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Shared actual-launch audit for FC1 energy benchmarks."""


class LaunchAudit:
    """Check actual FC1 launch values before eager execution or graph capture."""

    fields = {
        "block_m": "BLOCK_M",
        "block_n": "BLOCK_N",
        "block_k": "BLOCK_K",
        "num_buffers": "NUM_BUFFERS",
        "num_warps": "num_warps",
        "waves_per_eu": "waves_per_eu",
        "row_tile_factor": "ROW_TILE_FACTOR",
        "sparse_row_wmma": "SPARSE_ROW_WMMA",
        "sparse_row_epilogue": "SPARSE_ROW_EPILOGUE",
        "packed_epilogue_store": "PACKED_EPILOGUE_STORE",
    }

    def __init__(self, kernel, expected):
        self.kernel = kernel
        self.expected = {
            key: (
                expected.get(key, False)
                if key.startswith("sparse_row_") or key == "packed_epilogue_store"
                else expected[key]
            )
            for key in self.fields
        }
        self.launches = 0
        self.observed = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*args, **kwargs):
            bound = dict(zip(self.kernel.arg_names, args))
            bound.update(kwargs)
            if bound["APPLY_SWIGLU"]:
                actual = {
                    key: (
                        bound.get(name, False)
                        if key == "packed_epilogue_store"
                        else bound[name]
                    )
                    for key, name in self.fields.items()
                }
                self.launches += 1
                if actual not in self.observed:
                    self.observed.append(actual)
                assert bound["N"] == 3072 and bound["K"] == 2944
                assert (
                    actual == self.expected
                ), f"FC1 launch mismatch: expected {self.expected}, got {actual}"
            return launch(*args, **kwargs)

        return checked

    def summary(self):
        assert self.launches > 0, "No audited FC1 launch occurred"
        return dict(launches=self.launches, observed_configs=self.observed)


def effective_config(config, paired):
    """Resolve the tested c168 wrapper's paired-row config transformation."""
    resolved = dict(config)
    if paired:
        tiles = resolved["up_row_tiles"]
        resolved.update(
            block_n=tiles["block_n"],
            block_k=tiles["block_k"],
            num_buffers=min(
                tiles["num_buffers"], (2944 + tiles["block_k"] - 1) // tiles["block_k"]
            ),
            row_tile_factor=tiles["factor"],
        )
    else:
        resolved["row_tile_factor"] = 1
    resolved["block_m"] *= resolved["row_tile_factor"]
    return resolved
