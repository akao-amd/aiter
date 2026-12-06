# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Independent stored-byte certificate algebra for the diagnostic unit."""

PAGE = 64
CHANNELS = 64
WORD_MASK = (1 << PAGE) - 1


def finite_codes(row):
    """Classify exactly 64 stored e4m3fn bytes; 127 and 255 are nonfinite."""
    assert len(row) == CHANNELS
    assert all(type(code) is int and 0 <= code < 256 for code in row)
    return all(code not in (127, 255) for code in row)


def page_word(rows, length=64, enabled=True):
    """Return a word with unknown tails clear and invalid lengths fail closed."""
    assert len(rows) == PAGE and type(length) is int and type(enabled) is bool
    if not enabled or not 0 <= length <= PAGE:
        return 0
    return sum(1 << token for token in range(length) if finite_codes(rows[token]))


def invalidate_word(word, offset):
    assert type(word) is int and 0 <= word <= WORD_MASK
    assert type(offset) is int and 0 <= offset < PAGE
    return word & ~(1 << offset)


def publish_word(word, offset, row, enabled=True):
    """Publish after invalidation and store, under exclusive fixture ownership."""
    assert type(word) is int and 0 <= word <= WORD_MASK
    assert type(offset) is int and 0 <= offset < PAGE
    assert type(enabled) is bool
    assert word & (1 << offset) == 0, "Invalidate before publication"
    return word | ((1 << offset) if enabled and finite_codes(row) else 0)


def signed_word(word):
    assert type(word) is int and 0 <= word <= WORD_MASK
    return word if word < (1 << 63) else word - (1 << 64)


def touched_bytes(token, head, strides, capacity, heads):
    """Address set of one diagnostic head, or empty for a masked location."""
    assert type(token) is int and 0 <= head < heads
    assert len(strides) == 3 and all(type(s) is int and s > 0 for s in strides)
    if not 0 <= token < capacity:
        return set()
    return {
        token * strides[0] + head * strides[1] + channel * strides[2]
        for channel in range(CHANNELS)
    }
