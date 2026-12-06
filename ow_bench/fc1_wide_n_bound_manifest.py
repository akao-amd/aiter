# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Verify installed sources and independent B12 reference before capture."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import sglang
import triton

from ow_bench.fc1_wide_n_bound_reference import PIN, PATHS, reference


RELATIVES = PATHS + (
    "ow_bench/fc1_wide_n_bound_manifest.py",
    "ow_bench/fc1_wide_n_bound_reference.py",
    "ow_bench/fc1_wide_n_bound_serving.py",
    "ow_bench/fc1_wide_n_bound_energy.py",
    "ow_bench/fc1_wide_n_bound_common.py",
    "ow_bench/fc1_wide_n_bound_dispatch.py",
    "ow_bench/fc1_wide_n_config.py",
    "ow_bench/b8_audit.py",
    "ow_bench/power_sample.py",
    "ow_bench/test_fc1_wide_n_bound_selector.py",
    "ow_bench/test_fc1_wide_n_bound_reference.py",
    "ow_bench/test_fc1_wide_n_bound_source.py",
    "ow_bench/test_fc1_wide_n_bound_audit.py",
    "ow_bench/test_fc1_wide_n_bound_combinations.py",
    "ow_bench/test_routing_histogram_replay.py",
    "ow_bench/routing_histogram_replay.py",
    "ow_bench/data/d62r1_moe_histograms.json",
    "op_tests/triton_tests/moe/test_moe_a8w4_fc1_wide_n_bound.py",
    "op_tests/op_benchmarks/triton/bench_moe_a8w4_fc1_wide_n_bound.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aiter-pin", required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    root = Path(__file__).resolve().parents[1]
    sg = Path(sglang.__file__).resolve().parents[2]

    def head(path):
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip()

    assert head(root) == args.aiter_pin
    assert head(sg) == "a1deb9eead71624009248f5640fd07f49233d3ca"
    assert triton.__version__.startswith("3.9.")
    sources = {}
    for relative in RELATIVES:
        data = (root / relative).read_bytes()
        assert data == subprocess.check_output(
            ["git", "show", args.aiter_pin + ":" + relative], cwd=root
        )
        sources[relative] = hashlib.sha256(data).hexdigest()
    frontend = "python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py"
    data = (sg / frontend).read_bytes()
    assert data == subprocess.check_output(
        ["git", "show", head(sg) + ":" + frontend], cwd=sg
    )
    sources[frontend] = hashlib.sha256(data).hexdigest()
    wrapper, manifest = reference()
    assert manifest["pin"] == PIN
    assert (root / PATHS[0]).read_bytes() != subprocess.check_output(
        ["git", "show", PIN + ":" + PATHS[0]], cwd=root
    )
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        aiter=head(root),
        sglang=head(sg),
        triton=triton.__version__,
        installed_sources_match_pins=True,
        shader_bytes_equal_B12=False,
        source_sha256=sources,
        reference_manifest=manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
