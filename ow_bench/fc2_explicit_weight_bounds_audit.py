# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Check explicit FC2 weight extents while retaining the B11zk launch."""

from ow_bench.fc2_zero_weight_k_audit import LaunchAudit as WeightAudit


class LaunchAudit(WeightAudit):
    fields = WeightAudit.fields | {
        "explicit_weight_k_bounds": "EXPLICIT_WEIGHT_K_BOUNDS"
    }

    def __getitem__(self, grid):
        checked = super().__getitem__(grid)

        def launch(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            if bound["APPLY_SWIGLU"]:
                assert not bound["EXPLICIT_WEIGHT_K_BOUNDS"]
            else:
                assert bound["WEIGHT_K_LIMIT"] == 1440
            return checked(*pos, **kwargs)

        return launch
