# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment1
"""Audit B8 sparse FC1 and zero-tail ownership at actual public-wrapper launches."""

FLAGS = ("SPARSE_ROW_WMMA", "SPARSE_ROW_EPILOGUE", "PACKED_EPILOGUE_STORE")


def audit_flags(
    bound,
    sparse_wmma=True,
    sparse_epilogue=True,
    *,
    fc1_buffers=3,
    fc1_block_n=128,
    fc1_zero_pad=None,
):
    paired = bool(bound["APPLY_SWIGLU"] and bound["ROW_TILE_FACTOR"] == 2)
    expected = (
        paired and sparse_wmma,
        paired and sparse_epilogue,
        paired and sparse_epilogue,
    )
    for name, value in zip(FLAGS, expected):
        assert bound[name] == value, (name, bound[name], value)
    if paired:
        assert tuple(
            bound[key]
            for key in (
                "N",
                "K",
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_K",
                "NUM_BUFFERS",
                "num_warps",
            )
        ) == (3072, 2944, 32, fc1_block_n, 128, fc1_buffers, 4)
        if fc1_zero_pad is not None:
            assert bound["ZERO_PAD_N"] == fc1_zero_pad
    if bound["ZERO_PAD_N"]:
        assert paired and bound["grid_n"] == 23
    else:
        assert (
            bound["grid_n"] == (bound["N"] + bound["BLOCK_N"] - 1) // bound["BLOCK_N"]
        )
    return {name: bool(bound[name]) for name in FLAGS} | dict(
        zero_pad_n=bool(bound["ZERO_PAD_N"]),
        row_tile_factor=bound["ROW_TILE_FACTOR"],
        grid_n=bound["grid_n"],
    )
