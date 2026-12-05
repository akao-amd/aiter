# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Audit FC2 tile choices while holding B7 sparse FC1 fixed."""

from ow_bench.fc1_launch_audit import LaunchAudit as FC1Audit


class LaunchAudit:
    fields = FC1Audit.fields

    def __init__(self, kernel, expected):
        self.kernel = kernel
        self.expected = expected
        self.launches = dict(fc1=0, fc2=0)
        self.observed = dict(fc1=[], fc2=[])

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            role = "fc1" if bound["APPLY_SWIGLU"] else "fc2"
            actual = {key: bound[name] for key, name in self.fields.items()}
            wanted = {key: self.expected[role][key] for key in self.fields}
            assert actual == wanted, (role, actual, wanted)
            assert (bound["N"], bound["K"]) == (
                (3072, 2944) if role == "fc1" else (2880, 1536)
            )
            assert (
                bound["grid_n"]
                == (bound["N"] + bound["BLOCK_N"] - 1) // bound["BLOCK_N"]
            )
            assert grid == (bound["grid_m"] * bound["grid_n"],)
            assert not bound["EP_SCATTER"] and not bound["HAS_MX_OUT"]
            actual.update(
                n=bound["N"], k=bound["K"], grid_n=bound["grid_n"], total_grid=grid[0]
            )
            self.launches[role] += 1
            if actual not in self.observed[role]:
                self.observed[role].append(actual)
            return launch(*pos, **kwargs)

        return checked

    def summary(self):
        assert self.launches["fc1"] > 0 and self.launches["fc2"] > 0
        return dict(launches=self.launches, observed_configs=self.observed)


def expected_configs(fc1, fc2):
    """Keep the existing geometry fields and explicitly require all sparse bits."""
    result = {}
    for role, config in (("fc1", fc1), ("fc2", fc2)):
        sparse = role == "fc1"
        result[role] = {
            key: config[key]
            for key in LaunchAudit.fields
            if not key.startswith("sparse_") and key != "packed_epilogue_store"
        }
        result[role].update(
            sparse_row_wmma=sparse,
            sparse_row_epilogue=sparse,
            packed_epilogue_store=sparse,
        )
    return result
