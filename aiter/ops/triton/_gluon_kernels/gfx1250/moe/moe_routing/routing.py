# SPDX-License-Identifier: Apache-2.0
# BRIEF v1 + Amendment1: primary GPT-OSS packed routing counts, opt-in only.

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@gluon.jit
def scan_add(a, b):
    return a + b


@gluon.jit
def _group_count_sum(a0, a1, b0, b1):
    return (a0 + b0, a1 + b1)


@gluon.jit
def _read_group_counts(
    GroupCounts,
    stride_gc,
    n_tokens,
    GROUP_ROWS: gl.constexpr,
    BLOCK_GROUPS: gl.constexpr,
):
    gl.static_assert(GROUP_ROWS == 8 or GROUP_ROWS == 32)
    WORDS: gl.constexpr = 16 if GROUP_ROWS == 8 else 32
    load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [1, 32], [gl.num_warps(), 1], [1, 0]
    )
    groups = gl.arange(0, BLOCK_GROUPS, layout=gl.SliceLayout(1, load_layout))
    words = gl.arange(0, WORDS, layout=gl.SliceLayout(0, load_layout))
    packed = gl.load(
        GroupCounts + groups[:, None] * stride_gc + words[None, :],
        mask=groups[:, None] < gl.cdiv(n_tokens, GROUP_ROWS),
        other=0,
    ).to(gl.uint32)
    if GROUP_ROWS == 8:
        even, odd = gl.reduce(
            (packed & 252645135, packed >> 4 & 252645135), 0, _group_count_sum
        )
        combined = gl.join(even, odd)
        decode_layout: gl.constexpr = gl.BlockedLayout(
            [1, 4, 2], [32, 1, 1], [gl.num_warps(), 1, 1], [0, 1, 2]
        )
        combined = gl.convert_layout(
            combined, gl.SliceLayout(1, decode_layout), assert_trivial=True
        )
        shifts = (
            gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, decode_layout)))
            * 8
        )
        fields = combined[:, None, :] >> shifts[None, :, None] & 255
    else:
        combined = gl.sum(packed, 0)
        decode_layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [32, 1], [gl.num_warps(), 1], [0, 1]
        )
        combined = gl.convert_layout(
            combined, gl.SliceLayout(1, decode_layout), assert_trivial=True
        )
        shifts = gl.arange(0, 4, layout=gl.SliceLayout(0, decode_layout)) * 8
        fields = combined[:, None] >> shifts[None, :] & 255
    return gl.reshape(fields, (128,)).to(gl.int32)


_group_counts_repr = make_kernel_repr(
    "_combined_routing_decode_group_counts",
    ["GROUP_ROWS", "BLOCK_GROUPS", "BLOCK_TOKENS", "BLOCK_EXPERT_TILES", "BLOCK_MAP"],
)


@gluon.jit(repr=_group_counts_repr)
def _combined_routing_decode_group_counts(
    GatherIndx,
    ScatterIndx,
    GateScal,
    ExptScal,
    ExptIndx,
    Bitmatrix,
    stride_bm,
    stride_bn,
    n_tokens,
    ExpertHist,
    TokenStart,
    TileStart,
    MDTileInfo,
    max_num_tiles,
    BLOCK_TOKENS: gl.constexpr,
    BLOCK_EXPERT_TILES: gl.constexpr,
    BLOCK_MAP: gl.constexpr,
    GroupCounts=None,
    stride_gc=0,
    GROUP_ROWS: gl.constexpr = 0,
    BLOCK_GROUPS: gl.constexpr = 1,
):
    """Sort top4 gates for 128 experts without cross-program dependencies."""
    layout1: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    expert_id = gl.program_id(0)
    tokens = gl.arange(0, BLOCK_TOKENS, layout=layout1)
    if GROUP_ROWS > 0:
        hist = _read_group_counts(
            GroupCounts, stride_gc, n_tokens, GROUP_ROWS, BLOCK_GROUPS
        )
    else:
        all_gates = gl.arange(0, BLOCK_TOKENS * 4, layout=layout1)
        all_experts = gl.load(
            ExptIndx + all_gates, mask=all_gates < n_tokens * 4, other=0
        )
        hist = gl.histogram(
            all_experts.to(gl.int32), 128, mask=all_gates < n_tokens * 4, layout=layout1
        )
    experts = gl.arange(0, 128, layout=hist.type.layout)
    tiles = (hist + 15) // 16
    token_start = gl.sum(gl.where(experts < expert_id, hist, 0), 0)
    tile_start = gl.sum(gl.where(experts < expert_id, tiles, 0), 0)
    n_rows = gl.sum(gl.where(experts == expert_id, hist, 0), 0)
    n_tiles = (n_rows + 15) // 16
    gl.store(ExpertHist + expert_id, n_rows)
    gl.store(TokenStart + expert_id, token_start)
    gl.store(TileStart + expert_id, tile_start)
    block_ids = gl.arange(0, BLOCK_EXPERT_TILES, layout=layout1)
    gl.store(
        MDTileInfo + tile_start + block_ids,
        block_ids << 16 | expert_id,
        mask=block_ids < n_tiles,
    )
    if expert_id == 0:
        total_tiles = gl.sum(tiles, 0)
        gl.store(TokenStart + 128, n_tokens * 4)
        gl.store(TileStart + 128, total_tiles)
        map_ids = gl.arange(0, BLOCK_MAP, layout=layout1)
        gl.store(
            MDTileInfo + map_ids,
            -1,
            mask=(map_ids >= total_tiles) & (map_ids < max_num_tiles),
        )
    if n_rows == 0:
        return
    expert_bits = gl.load(
        Bitmatrix + expert_id // 32 * stride_bn + tokens * stride_bm,
        mask=tokens < n_tokens,
        other=0,
    )
    belongs = expert_bits >> expert_id % 32 & 1 != 0
    middle = gl.load(ExptIndx + tokens * 4 + 2, mask=belongs, other=0)
    slot_base = gl.where(middle <= expert_id, 2, 0)
    first = gl.load(ExptIndx + tokens * 4 + slot_base, mask=belongs, other=0)
    gate_ids = tokens * 4 + slot_base + (first != expert_id).to(gl.int32)
    rank = gl.associative_scan(belongs.to(gl.int32), 0, scan_add) - 1
    sorted_ids = token_start + rank
    weights = gl.load(ExptScal + gate_ids, mask=belongs, other=0)
    gl.store(GatherIndx + sorted_ids, gate_ids, mask=belongs)
    gl.store(ScatterIndx + gate_ids, sorted_ids, mask=belongs)
    gl.store(GateScal + sorted_ids, weights, mask=belongs)
