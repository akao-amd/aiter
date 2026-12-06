# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Record installed pins and native compiler before the benchmark-only screen."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import sglang
import triton


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aiter-pin", required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    root = Path(__file__).resolve().parents[1]
    sg = Path(sglang.__file__).resolve().parents[2]

    def head(path):
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    assert head(root) == args.aiter_pin
    assert head(sg) == "a1deb9eead71624009248f5640fd07f49233d3ca"
    assert triton.__version__.startswith("3.9.")
    relatives = (
        "aiter/ops/triton/moe/moe_op_gemm_a8w4.py",
        "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py",
        "aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4/DEFAULT.json",
        "ow_bench/sparse_fc1_buffers_common.py",
        "ow_bench/routing_histogram_replay.py",
        "ow_bench/data/d62r1_moe_histograms.json",
        "ow_bench/sparse_fc1_buffers_config.py",
        "ow_bench/sparse_fc1_buffers_energy.py",
        "ow_bench/sparse_fc1_buffers_serving.py",
    )
    files = [root / p for p in relatives]
    for path in files[:3]:
        stock = subprocess.run(
            [
                "git",
                "show",
                "40c2bdd475e5b0b726394e65e3e1bc460606396e:"
                + str(path.relative_to(root)),
            ],
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout
        assert stock == path.read_bytes()
    files.append(
        sg / "python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py"
    )
    result = dict(
        brief="v1 + Amendment1",
        status="pass",
        aiter=head(root),
        sglang=head(sg),
        triton=triton.__version__,
        production_kernel_wrapper_config_byte_equal_B12=True,
        source_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
