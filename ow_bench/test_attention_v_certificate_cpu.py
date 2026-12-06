# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""CPU specification gates; they do not execute GPU primitives."""

import itertools

import pytest
import torch

from ow_bench.attention_v_certificate_spec import (
    WORD_MASK,
    finite_codes,
    invalidate_word,
    page_word,
    publish_word,
    signed_word,
    touched_bytes,
)


@pytest.mark.parametrize("code", range(256))
def test_all_e4m3fn_codes(code):
    byte = torch.tensor([code], dtype=torch.uint8, device="cpu")
    assert finite_codes([code] * 64) is bool(
        torch.isfinite(byte.view(torch.float8_e4m3fn).float()).item()
    )


@pytest.mark.parametrize("token", range(64))
@pytest.mark.parametrize("code", (0, 126, 127, 128, 254, 255))
def test_each_bit_stored_publication(token, code):
    clear = invalidate_word(WORD_MASK, token)
    actual = publish_word(clear, token, [code] * 64)
    assert actual == (WORD_MASK if code not in (127, 255) else clear)
    assert publish_word(clear, token, [code] * 64, enabled=False) == clear
    assert (signed_word(actual) & WORD_MASK) == actual


@pytest.mark.parametrize("length", range(-1, 66))
def test_bulk_tail_and_unknown_lengths(length):
    rows = [[0] * 64 for _ in range(64)]
    expected = (1 << length) - 1 if 0 <= length <= 64 else 0
    assert page_word(rows, length) == expected
    assert page_word(rows, length, enabled=False) == 0


def test_nonfinite_overwrite_and_reuse():
    finite, bad = [1] * 64, [1] * 64
    bad[49] = 255
    word = WORD_MASK
    for offset in (0, 31, 32, 63):
        word = invalidate_word(word, offset)
        word = publish_word(word, offset, bad)
        assert word & (1 << offset) == 0
        word = publish_word(word, offset, finite)
        assert word & (1 << offset)
    assert page_word([[127] * 64 for _ in range(64)]) == 0
    with pytest.raises(AssertionError, match="Invalidate"):
        publish_word(word, 0, bad)


@pytest.mark.parametrize("heads", (1, 4, 8))
@pytest.mark.parametrize("strided", (False, True))
def test_address_plan_and_masked_locations(heads, strided):
    channel = 2 if strided else 1
    head_stride = 64 * channel + (11 if strided else 0)
    token_stride = heads * head_stride + (17 if strided else 0)
    strides = (token_stride, head_stride, channel)
    all_bytes = set()
    for token, head in itertools.product(range(256), range(heads)):
        addresses = touched_bytes(token, head, strides, 256, heads)
        assert len(addresses) == 64 and addresses.isdisjoint(all_bytes)
        all_bytes.update(addresses)
    assert min(all_bytes) == 0
    assert max(all_bytes) < 256 * token_stride
    for token in (-257, -1, 256, 513):
        assert not touched_bytes(token, 0, strides, 256, heads)
