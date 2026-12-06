# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Independent packed-count reference and strided-safe poisoned replay checks."""

import torch


def exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def poison(tensors):
    for tensor in tensors:
        temporary = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        temporary.view(torch.uint8).fill_(0xA5)
        tensor.copy_(temporary)


def expected_counts(ids, group):
    assert ids.shape == (168, 4) and group in (8, 32)
    groups = (168 + group - 1) // group
    counts = torch.zeros((groups, 128), dtype=torch.int64, device=ids.device)
    rows = (torch.arange(168, device=ids.device) // group).repeat_interleave(4)
    indices = rows * 128 + ids.flatten().long()
    counts.flatten().scatter_add_(0, indices, torch.ones_like(indices))
    assert counts.max().item() <= group
    bits = 4 if group == 8 else 8
    fields = 32 // bits
    shifts = torch.arange(fields, device=ids.device) * bits
    return (
        (counts.reshape(groups, 128 // fields, fields) << shifts)
        .sum(-1)
        .to(torch.uint32)
    )
