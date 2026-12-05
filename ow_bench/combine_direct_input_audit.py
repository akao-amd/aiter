# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Require retained MoE kernels plus actual direct/stock grouped combine launches."""

from ow_bench.fc2_zero_weight_k_audit import LaunchAudit as MoEAudit


class CombineAudit:
    def __init__(self, kernel, enabled, records):
        self.kernel, self.enabled, self.records = kernel, enabled, records

    def __getitem__(self, grid):
        assert tuple(grid) == (168,), grid
        launch = self.kernel[grid]

        def checked(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            enabled = self.enabled() if callable(self.enabled) else self.enabled
            assert type(enabled) is bool and type(bound["DIRECT_X_BUFFER"]) is bool
            expected = dict(
                M=672,
                N=2880,
                NPAD=4096,
                B=1,
                K=4,
                NUM_WARPS=8,
                num_warps=8,
                HAS_EXT_RESIDUAL=False,
                DIRECT_X_BUFFER=enabled,
                stride_xm=2880,
                stride_om=2880,
                stride_on=1,
            )
            actual = {k: bound[k] for k in expected}
            assert actual == expected, (actual, expected)
            assert str(bound["X"].dtype) == str(bound["Out"].dtype) == "torch.bfloat16"
            self.records.append(actual)
            return launch(*pos, **kwargs)

        return checked


class LaunchAudit(MoEAudit):
    def __init__(self, kernel, expected):
        super().__init__(kernel, expected)
        self.combine_enabled = expected["combine_direct_input"]
        self.combine_records = []

    def __getitem__(self, grid):
        launch = super().__getitem__(grid)

        def checked(*pos, **kwargs):
            bound = dict(zip(self.kernel.arg_names, pos)) | kwargs
            assert bound["waves_per_eu"] == 0
            return launch(*pos, **kwargs)

        return checked

    def wrap_combine(self, kernel):
        return CombineAudit(kernel, self.combine_enabled, self.combine_records)

    def summary(self):
        result = super().summary()
        assert len(self.combine_records) == self.fc2_launches
        result.update(
            combine_launches=len(self.combine_records),
            direct_combine_launches=sum(
                r["DIRECT_X_BUFFER"] for r in self.combine_records
            ),
            observed_combine=[
                dict(t)
                for t in sorted({tuple(r.items()) for r in self.combine_records})
            ],
        )
        return result
