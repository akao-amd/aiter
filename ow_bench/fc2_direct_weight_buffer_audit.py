# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Check direct FC2 weight loads while retaining the B12 launch."""

from ow_bench.fc2_zero_weight_k_audit import LaunchAudit as WeightAudit


class LaunchAudit(WeightAudit):
    fields = WeightAudit.fields | {"direct_weight_buffer": "DIRECT_WEIGHT_BUFFER"}

    def __getitem__(self, grid):
        checked = super().__getitem__(grid)

        def launch(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            if bound["APPLY_SWIGLU"]:
                assert not bound["DIRECT_WEIGHT_BUFFER"]
            else:
                assert bound["WEIGHT_K_LIMIT"] == 1440
            return checked(*pos, **kwargs)

        return launch
