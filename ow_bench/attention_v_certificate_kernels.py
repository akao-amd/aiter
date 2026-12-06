# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Diagnostic certificate primitives. No production pool or attention integration."""

import triton
import triton.language as tl


@triton.jit
def invalidate_tokens(Locations, Words, CAPACITY: tl.constexpr, HEADS: tl.constexpr):
    token = tl.load(Locations + tl.program_id(0)).to(tl.int64)
    head = tl.program_id(1)
    valid = (token >= 0) & (token < CAPACITY)
    bit = tl.full((), 1, tl.uint64) << (token % 64).to(tl.uint64)
    tl.atomic_and(
        Words + (token // 64) * HEADS + head,
        ~bit.to(tl.int64),
        mask=valid,
        sem="relaxed",
        scope="gpu",
    )


@triton.jit
def publish_stored_tokens(
    Values,
    Locations,
    Words,
    Enabled,
    STRIDE_TOKEN: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    STRIDE_CHANNEL: tl.constexpr,
    CAPACITY: tl.constexpr,
    HEADS: tl.constexpr,
):
    token = tl.load(Locations + tl.program_id(0)).to(tl.int64)
    head = tl.program_id(1)
    channels = tl.arange(0, 64)
    valid = (token >= 0) & (token < CAPACITY)
    codes = tl.load(
        Values + token * STRIDE_TOKEN + head * STRIDE_HEAD + channels * STRIDE_CHANNEL,
        mask=valid,
        other=127,
    )
    finite = tl.sum(((codes & 127) != 127).to(tl.int32), 0) == 64
    enabled = tl.load(Enabled) != 0
    bit = tl.full((), 1, tl.uint64) << (token % 64).to(tl.uint64)
    tl.atomic_or(
        Words + (token // 64) * HEADS + head,
        bit,
        mask=valid & finite & enabled,
        sem="relaxed",
        scope="gpu",
    )


@triton.jit
def write_cast_tokens(
    Source,
    Values,
    Scales,
    Locations,
    Words,
    Enabled,
    SOURCE_TOKEN: tl.constexpr,
    SOURCE_HEAD: tl.constexpr,
    SOURCE_CHANNEL: tl.constexpr,
    STRIDE_TOKEN: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    STRIDE_CHANNEL: tl.constexpr,
    CAPACITY: tl.constexpr,
    HEADS: tl.constexpr,
    PUBLISH: tl.constexpr,
):
    slot = tl.program_id(0)
    head = tl.program_id(1)
    token = tl.load(Locations + slot).to(tl.int64)
    valid = (token >= 0) & (token < CAPACITY)
    channels = tl.arange(0, 64)
    values = tl.load(
        Source + slot * SOURCE_TOKEN + head * SOURCE_HEAD + channels * SOURCE_CHANNEL,
        mask=valid,
        other=0,
    ).to(tl.float32)
    scale = tl.load(Scales + head)
    converted = (values / scale).to(tl.float8e4nv)
    codes = converted.to(tl.uint8, bitcast=True)
    tl.store(
        Values + token * STRIDE_TOKEN + head * STRIDE_HEAD + channels * STRIDE_CHANNEL,
        codes,
        mask=valid,
    )
    if PUBLISH:
        finite = tl.sum(((codes & 127) != 127).to(tl.int32), 0) == 64
        enabled = tl.load(Enabled) != 0
        bit = tl.full((), 1, tl.uint64) << (token % 64).to(tl.uint64)
        tl.atomic_or(
            Words + (token // 64) * HEADS + head,
            bit,
            mask=valid & finite & enabled,
            sem="relaxed",
            scope="gpu",
        )


@triton.jit
def publish_pages(
    Values,
    Lengths,
    Words,
    Enabled,
    STRIDE_TOKEN: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    STRIDE_CHANNEL: tl.constexpr,
    HEADS: tl.constexpr,
):
    page = tl.program_id(0)
    head = tl.program_id(1)
    tokens = tl.arange(0, 64)
    channels = tl.arange(0, 64)
    length = tl.load(Lengths + page)
    valid = (tokens < length) & (length >= 0) & (length <= 64)
    codes = tl.load(
        Values
        + (page * 64 + tokens[:, None]) * STRIDE_TOKEN
        + head * STRIDE_HEAD
        + channels[None, :] * STRIDE_CHANNEL,
        mask=valid[:, None],
        other=127,
    )
    finite = tl.sum(((codes & 127) != 127).to(tl.int32), 1) == 64
    bits = tl.full((64,), 1, tl.uint64) << tokens.to(tl.uint64)
    word = tl.sum(tl.where(valid & finite, bits, 0), 0)
    enabled = tl.load(Enabled) != 0
    tl.store(Words + page * HEADS + head, tl.where(enabled, word, 0))


@triton.jit
def read_words(Words, Enabled, Observed, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    enabled = tl.load(Enabled) != 0
    word = tl.load(Words + indices, mask=indices < COUNT, other=0)
    tl.store(Observed + indices, tl.where(enabled, word, 0), mask=indices < COUNT)
