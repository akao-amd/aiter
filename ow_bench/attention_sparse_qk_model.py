"""BRIEF v1 + Amendment1: CPU address and packing model for a unit probe.

Sparse lane and metadata formulas are hypotheses until the native unit
probe passes. The dense formulas follow Triton's WMMA v3 linear layout.
"""

from itertools import combinations


PAIRS = tuple(combinations(range(4), 2))


def old_k_index(column):
    assert 0 <= column < 128
    return (column // 4) * 2 + column % 2 + ((column // 2) % 2) * 64


def dense_k(lane, element):
    assert 0 <= lane < 32 and 0 <= element < 64
    return element % 16 + (lane // 16) * 16 + (element // 16) * 32


def compressed_k(lane, element):
    assert 0 <= lane < 32 and 0 <= element < 32
    return element % 8 + (lane // 16) * 8 + (element // 8) * 16


def output_coord(lane, register):
    assert 0 <= lane < 32 and 0 <= register < 8
    return (lane // 16) * 8 + register, lane % 16


def expand_compressed(row, index):
    assert 0 <= row < 16 and 0 <= index < 64
    return (index // 2) * 4 + (row // 8) * 2 + index % 2


def metadata_words(lane, pair):
    assert 0 <= lane < 32 and tuple(pair) in PAIRS
    # Two bits per compressed element; bit order is tested on the device.
    words = [0, 0]
    for element in range(32):
        index = compressed_k(lane, element)
        position = pair[index % 2]
        words[element // 16] |= position << (2 * (element % 16))
    return tuple(words)


def pack_bytes(values):
    assert len(values) == 4 and all(0 <= x <= 255 for x in values)
    value = sum(x << (8 * i) for i, x in enumerate(values))
    return value if value < 2**31 else value - 2**32


def unpack_bytes(value):
    return tuple((value >> (8 * i)) & 255 for i in range(4))


def audit():
    """Prove finite matrix algebra and all fixed probe addresses on the CPU."""
    permutation = [old_k_index(c) for c in range(128)]
    assert sorted(permutation) == list(range(128))
    dense_seen, compressed_seen, output_seen = set(), set(), set()
    for lane in range(32):
        row = lane % 16
        for element in range(64):
            key = (row, dense_k(lane, element))
            assert key not in dense_seen
            dense_seen.add(key)
        for element in range(32):
            key = (row, compressed_k(lane, element))
            assert key not in compressed_seen
            compressed_seen.add(key)
        for register in range(8):
            key = output_coord(lane, register)
            assert key not in output_seen
            output_seen.add(key)
    assert len(dense_seen) == 16 * 128
    assert len(compressed_seen) == 16 * 64
    assert len(output_seen) == 16 * 16
    addresses = {}
    for name, registers in (
        ("dense_A", 16),
        ("B", 16),
        ("sparse_A", 8),
        ("C", 8),
        ("I", 2),
        ("O", 8),
    ):
        offsets = [lane + 32 * r for r in range(registers) for lane in range(32)]
        assert sorted(offsets) == list(range(registers * 32))
        addresses[name] = {
            "elements": len(offsets),
            "min": min(offsets),
            "max": max(offsets),
            "bytes": 4 * len(offsets),
        }
    for row in range(16):
        head = row // 8
        selected = [expand_compressed(row, i) for i in range(64)]
        assert [old_k_index(c) for c in selected] == list(
            range(head * 64, (head + 1) * 64)
        )
        assert all(sum(c // 4 == group for c in selected) == 2 for group in range(32))
    metadata_cases = 0
    for pair in PAIRS:
        for lane in range(32):
            words = metadata_words(lane, pair)
            for e in range(32):
                decoded = (words[e // 16] >> (2 * (e % 16))) & 3
                assert decoded == pair[compressed_k(lane, e) % 2]
                metadata_cases += 1
    for x in range(256):
        values = (x, 255 - x, (x * 3) % 256, (x * 7) % 256)
        assert unpack_bytes(pack_bytes(values)) == values
    # Independent finite block-diagonal and permuted products, every entry.
    query = [[((r + 3) * (k + 5)) % 13 - 6 for k in range(64)] for r in range(16)]
    key = [[((k + 7) * (n + 2)) % 11 - 5 for n in range(16)] for k in range(128)]
    for row in range(16):
        head = row // 8
        for column in range(16):
            original = sum(
                query[row][d] * key[head * 64 + d][column] for d in range(64)
            )
            sparse = sum(
                query[row][d] * key[old_k_index(expand_compressed(row, d))][column]
                for d in range(64)
            )
            assert original == sparse
    return {
        "brief": "v1 + Amendment1",
        "cpu_audit": "pass",
        "gpu_executed": False,
        "dense_coordinates": len(dense_seen),
        "compressed_coordinates": len(compressed_seen),
        "output_coordinates": len(output_seen),
        "addresses": addresses,
        "metadata_model_positions": metadata_cases,
        "product_entries": 256,
        "native_metadata_proven": False,
        "full_attention_proven": False,
        "energy_claim": False,
        "nomination_allowed": False,
    }
