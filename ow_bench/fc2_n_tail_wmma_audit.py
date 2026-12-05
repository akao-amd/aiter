# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Check narrow-tail launches and retain B11zk's FC2 weight bound."""

from ow_bench.fc2_zero_weight_k_audit import LaunchAudit as WeightBoundAudit


class LaunchAudit(WeightBoundAudit):
    fields = WeightBoundAudit.fields | {"n_tail_wmma": "N_TAIL_WMMA"}

    def __getitem__(self, grid):
        launch = super().__getitem__(grid)

        def checked(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            if bound["APPLY_SWIGLU"]:
                assert not bound["N_TAIL_WMMA"]
            elif bound["N_TAIL_WMMA"]:
                assert bound["WEIGHT_K_LIMIT"] == 1440
                assert bound["XCD_SWIZZLE"] == 1
                assert bound["stride_y_m"] == 2880 and bound["stride_y_n"] == 1
                assert bound["GatherIndx"] is None and bound["XMxScale"] is None
                assert not bound["EP_SCATTER"] and not bound["HAS_MX_OUT"]
            return launch(*pos, **kwargs)

        return checked
