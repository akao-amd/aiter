# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Frozen B14 wrapper/shader and opt-in candidate through the real frontend."""

from contextlib import contextmanager
from functools import lru_cache, partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from ow_bench import fc2_streamed_pair_x_common as gate


PIN = "f409f7cca7247b5ae5abc1f396dae883acaafbb3"
ROOT = Path(__file__).resolve().parents[1]
PATHS = (
    "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py",
    "aiter/ops/triton/moe/moe_op_gemm_a8w4.py",
    "aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4/DEFAULT.json",
    "aiter/ops/triton/_triton_kernels/common/pid_preprocessing.py",
)


@lru_cache(maxsize=1)
def reference():
    directory = Path(os.environ["TRITON_CACHE_DIR"]).parent / "B14_reference"
    directory.mkdir(parents=True, exist_ok=True)
    sources = [
        subprocess.check_output(["git", "show", PIN + ":" + p], cwd=ROOT) for p in PATHS
    ]

    def load(name, blob):
        path = directory / (name + ".py")
        if path.exists():
            assert path.read_bytes() == blob
        else:
            path.write_bytes(blob)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        assert name not in sys.modules
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
        return module

    helper = load("B14_fc2_streamed_pair_x_reference_pid", sources[3])
    kernel = load("B14_fc2_streamed_pair_x_reference_shader", sources[0])
    kernel.pid_grid = helper.pid_grid
    wrapper = load("B14_fc2_streamed_pair_x_reference_wrapper", sources[1])
    config = json.loads(sources[2])
    wrapper._moe_gemm_a8w4_decode_gluon = kernel._moe_gemm_a8w4_decode

    def dispatch(name, arch, backend):
        assert (name, arch, backend) == ("A8W4", "gfx1250", "gluon")
        return config

    wrapper.get_moe_dispatch = dispatch
    manifest = dict(
        pin=PIN,
        source_sha256={
            p: hashlib.sha256(s).hexdigest()
            for p, s in zip(PATHS, sources, strict=True)
        },
        independent_wrapper_shader_and_config=True,
        independent_pid_helper=True,
    )
    (directory / "reference_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return wrapper, manifest


@contextmanager
def selected(front, moe, route, streamed_pair, *, original=False):
    assert type(streamed_pair) is bool
    assert not original or not streamed_pair
    selected_moe = reference()[0] if original else moe
    original_audit = gate.LaunchAudit
    _, _, quant = front._import_aiter_w4a8()
    fused_gather = front._FUSED_GATHER_QUANT
    with gate.b14_config(front, selected_moe, route), patch.object(
        front, "_FUSED_GATHER_QUANT", fused_gather
    ), patch.object(
        gate,
        "LaunchAudit",
        partial(original_audit, streamed_pair=streamed_pair),
    ), patch.object(
        front, "_import_aiter_w4a8", lambda: (route, selected_moe.moe_gemm_a8w4, quant)
    ):
        if original:
            yield selected_moe
        else:
            with patch.object(moe, "_FC2_STREAMED_PAIR_X", streamed_pair):
                yield selected_moe


def call(
    front,
    moe,
    route,
    hidden,
    router,
    a13,
    a2,
    kwargs,
    streamed_pair,
    *,
    original=False,
):
    with selected(front, moe, route, streamed_pair, original=original) as selected_moe:
        return gate.call_stages(
            front, selected_moe, route, hidden, router, a13, a2, kwargs, 3
        )
