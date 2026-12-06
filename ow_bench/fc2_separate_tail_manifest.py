# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Verify installed sources and independent B14 reference before capture."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import sglang
import triton

from ow_bench.fc2_streamed_pair_x_reference import PIN, reference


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
    relatives = (
        "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py",
        "aiter/ops/triton/moe/moe_op_gemm_a8w4.py",
        "aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4/DEFAULT.json",
        "aiter/ops/triton/_triton_kernels/common/pid_preprocessing.py",
        "ow_bench/fc2_separate_tail_manifest.py",
        "ow_bench/fc2_separate_tail_reference.py",
        "ow_bench/fc2_separate_tail_serving.py",
        "ow_bench/fc2_separate_tail_energy.py",
        "ow_bench/fc2_streamed_pair_x_common.py",
        "ow_bench/fc2_streamed_pair_x_dispatch.py",
        "ow_bench/fc2_streamed_pair_x_reference.py",
        "ow_bench/fc2_streamed_pair_x_retained_audit.py",
        "ow_bench/power_sample.py",
        "ow_bench/test_routing_histogram_replay.py",
        "ow_bench/test_fc2_separate_tail_reference.py",
        "ow_bench/test_fc2_separate_tail_selector.py",
        "ow_bench/test_fc2_separate_tail_audit.py",
        "op_tests/triton_tests/moe/test_moe_a8w4_fc2_separate_tail.py",
        "op_tests/op_benchmarks/triton/bench_moe_a8w4_fc2_separate_tail.py",
        "ow_bench/sparse_fc1_buffers_config.py",
        "ow_bench/routing_histogram_replay.py",
        "ow_bench/data/d62r1_moe_histograms.json",
    )
    sources = {}
    for relative in relatives:
        path = root / relative
        blob = path.read_bytes()
        assert (
            subprocess.check_output(
                ["git", "show", args.aiter_pin + ":" + relative], cwd=root
            )
            == blob
        )
        sources[relative] = hashlib.sha256(blob).hexdigest()
    frontend = "python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py"
    blob = (sg / frontend).read_bytes()
    assert blob == subprocess.check_output(
        ["git", "show", head(sg) + ":" + frontend], cwd=sg
    )
    sources[frontend] = hashlib.sha256(blob).hexdigest()
    _, manifest = reference()
    assert manifest["pin"] == PIN
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        aiter=head(root),
        sglang=head(sg),
        triton=triton.__version__,
        installed_sources_match_pins=True,
        source_sha256=sources,
        reference_manifest=manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
