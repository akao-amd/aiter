# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Audit both B11zk reference and persistent activation-cache launches."""

from ow_bench.b8_audit import audit_flags


class LaunchAudit:
    def __init__(self, expected):
        self.expected = expected
        self.fc1_launches = self.fc2_launches = self.cached_launches = 0
        self.observed = []

    def wrap(self, kernel, persistent=False):
        audit = self

        class CheckedKernel:
            def __getitem__(self, grid):
                launch = kernel[grid]

                def checked(*pos, **kwargs):
                    bound = dict(zip(kernel.arg_names, pos)) | kwargs
                    audit.validate(bound, grid, persistent)
                    return launch(*pos, **kwargs)

                return checked

        return CheckedKernel()

    def validate(self, bound, grid, persistent):
        assert bound["num_tokens"] == 672
        if not persistent:
            features = audit_flags(bound)
        else:
            features = dict(
                cache_activations=bound["CACHE_ACTIVATIONS"],
                persistent_iters=bound["N_ITERS"],
            )
        if bound["APPLY_SWIGLU"]:
            assert not persistent
            assert bound["ZERO_PAD_N"] and bound["WEIGHT_K_LIMIT"] == 0
            assert bound["N"] == 3072 and bound["K"] == 2944
            assert bound["BLOCK_M"] == 32 and bound["BLOCK_N"] == 128
            assert bound["BLOCK_K"] == 128 and bound["NUM_BUFFERS"] == 3
            assert bound["ROW_TILE_FACTOR"] == 2 and bound["grid_n"] == 23
            assert grid == (bound["grid_m"] * 23,)
            self.fc1_launches += 1
        else:
            assert bound["N"] == 2880 and bound["K"] == 1536
            assert bound["WEIGHT_K_LIMIT"] == 1440
            actual = {
                key: bound[name]
                for key, name in dict(
                    block_m="BLOCK_M",
                    block_n="BLOCK_N",
                    block_k="BLOCK_K",
                    num_buffers="NUM_BUFFERS",
                    num_warps="num_warps",
                    waves_per_eu="waves_per_eu",
                ).items()
            }
            assert actual == {key: self.expected[key] for key in actual}
            assert persistent == self.expected["cache_activations"]
            assert self.expected["persistent_iters"] == (2 if persistent else 1)
            if persistent:
                assert bound["CACHE_ACTIVATIONS"] and bound["N_ITERS"] == 2
                assert bound["num_blocks_n"] == 12 and grid == (bound["grid_m"] * 6,)
                assert bound["GatherIndx"] is None and bound["XMxScale"] is None
                assert not bound["HAS_MX_OUT"]
            else:
                assert bound["ROW_TILE_FACTOR"] == 1 and bound["grid_n"] == 12
                assert not bound["ZERO_PAD_N"]
                assert grid == (bound["grid_m"] * 12,)
            self.fc2_launches += 1
            self.cached_launches += int(persistent)
        features.update(
            role="fc1" if bound["APPLY_SWIGLU"] else "fc2",
            N=bound["N"],
            K=bound["K"],
            weight_k_limit=bound["WEIGHT_K_LIMIT"],
        )
        features.update(
            {
                key: bound[name]
                for key, name in dict(
                    block_m="BLOCK_M",
                    block_n="BLOCK_N",
                    block_k="BLOCK_K",
                    num_buffers="NUM_BUFFERS",
                    num_warps="num_warps",
                    waves_per_eu="waves_per_eu",
                ).items()
            }
        )
        features.update(
            row_tile_factor=bound.get("ROW_TILE_FACTOR", 1),
            grid_n=bound["num_blocks_n"] if persistent else bound["grid_n"],
            zero_pad_n=bound.get("ZERO_PAD_N", False),
            cache_activations=persistent,
            persistent_iters=bound["N_ITERS"] if persistent else 1,
        )
        if persistent:
            features.update(
                SPARSE_ROW_WMMA=False,
                SPARSE_ROW_EPILOGUE=False,
                PACKED_EPILOGUE_STORE=False,
            )
        if features not in self.observed:
            self.observed.append(features)

    def summary(self):
        assert self.fc1_launches and self.fc2_launches
        assert bool(self.cached_launches) == self.expected["cache_activations"]
        return dict(
            fc1_launches=self.fc1_launches,
            fc2_launches=self.fc2_launches,
            cached_launches=self.cached_launches,
            observed_configs=self.observed,
        )
