# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Replay measured expert counts with deterministic legal four-expert rows."""

import hashlib
import json
from pathlib import Path


DATA = Path(__file__).parent / "data/d62r1_moe_histograms.json"
DATA_SHA256 = "f6b065eee0f274dab9f85c2931a7d258f036356f7e848f4efd4a0febff24d59a"


def assign_top4(counts):
    assert type(counts) is list and len(counts) == 128
    assert all(type(x) is int and 0 <= x <= 168 for x in counts)
    assert sum(counts) == 672
    capacity, ids = [4] * 168, [[] for _ in range(168)]
    for expert in sorted(range(128), key=lambda e: (-counts[e], e)):
        tokens = sorted(range(168), key=lambda t: (-capacity[t], t))[: counts[expert]]
        assert all(capacity[t] > 0 for t in tokens)
        for token in tokens:
            ids[token].append(expert)
            capacity[token] -= 1
    assert not any(capacity)
    assert all(len(row) == len(set(row)) == 4 for row in ids)
    actual = [0] * 128
    for row in ids:
        for expert in row:
            actual[expert] += 1
    assert actual == counts
    return ids


def dataset():
    raw = DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DATA_SHA256
    result = json.loads(raw)
    assert result["brief"] == "v1 + Amendment1"
    assert result["kind"] == "D62r1_benchmark_routing_histograms"
    assert result["source"]["aiter"] == "40c2bdd475e5b0b726394e65e3e1bc460606396e"
    assert result["source"]["sglang"] == "d9b4bf6e869546c9feae6edd40ae283cafd9ad36"
    observations = result["observations"]
    assert len(observations) == 720
    for index, row in enumerate(observations):
        assert type(row["sample"]) is int and type(row["layer"]) is int
        assert (row["sample"], row["layer"]) == divmod(index, 36)
        assign_top4(row["counts"])
    return observations, hashlib.sha256(raw).hexdigest()


def logits(observation, *, dtype, device):
    import torch

    indices = torch.tensor(
        assign_top4(observation["counts"]), dtype=torch.int64, device=device
    )
    result = torch.full((168, 128), -100.0, dtype=dtype, device=device)
    result.scatter_(1, indices, 1.0)
    return result


def check_counts(tensor, observation):
    assert tensor.cpu().tolist() == observation["counts"], (
        observation["sample"],
        observation["layer"],
    )
