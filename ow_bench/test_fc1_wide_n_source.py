# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Complete production source restoration and narrow config scope."""

import ast
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
PIN = "40c2bdd475e5b0b726394e65e3e1bc460606396e"
WRAPPER = "aiter/ops/triton/moe/moe_op_gemm_a8w4.py"
KERNEL = "aiter/ops/triton/_gluon_kernels/gfx1250/moe/moe_op_gemm_a8w4.py"
CONFIG = "aiter/ops/triton/configs/gfx1250/gluon/moe/a8w4/DEFAULT.json"


def original(path):
    return subprocess.check_output(["git", "show", PIN + ":" + path], cwd=ROOT)


class Restore(ast.NodeTransformer):
    def __init__(self):
        self.edits = Counter()

    def visit_Assign(self, node):
        if (
            isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_GPT_OSS_FC1_WIDE_N"
        ):
            self.edits["flag"] += 1
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        if (
            isinstance(node.test, ast.BoolOp)
            and isinstance(node.test.values[0], ast.Name)
            and node.test.values[0].id == "_GPT_OSS_FC1_WIDE_N"
        ):
            self.edits["selector"] += 1
            assert not node.orelse
            return None
        if ast.unparse(node.test) == "'wide_up_row_tiles' in cfg":
            self.edits["getter"] += 1
            assert not node.orelse
            return None
        return self.generic_visit(node)


def test_complete_wrapper_restores_B12():
    restore = Restore()
    actual = restore.visit(ast.parse((ROOT / WRAPPER).read_bytes()))
    assert ast.dump(actual, include_attributes=False) == ast.dump(
        ast.parse(original(WRAPPER)), include_attributes=False
    )
    assert restore.edits == dict(flag=1, selector=1, getter=1)


def test_shader_bytes_equal_B12():
    assert (ROOT / KERNEL).read_bytes() == original(KERNEL)


def test_only_one_existing_config_row_gains_an_optional_alternative():
    config = json.loads((ROOT / CONFIG).read_bytes())
    frozen = json.loads(original(CONFIG))
    original_copy = deepcopy(config)
    rows = [key for key, value in config.items() if "wide_up_row_tiles" in value]
    assert rows == ["bm16_n3072_k2944_xlarge"]
    assert config[rows[0]].pop("wide_up_row_tiles") == dict(
        block_n=256, block_k=128, num_buffers=2
    )
    assert config == frozen
    assert json.loads((ROOT / CONFIG).read_bytes()) == original_copy


@pytest.mark.parametrize(
    "value,expected",
    (
        (None, False),
        ("", False),
        ("0", False),
        ("1", True),
        ("true", False),
        ("2", False),
    ),
)
def test_feature_environment_defaults_off(value, expected):
    flag = next(
        n
        for n in ast.parse((ROOT / WRAPPER).read_bytes()).body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "_GPT_OSS_FC1_WIDE_N"
    )
    namespace = dict(
        os=SimpleNamespace(
            environ={} if value is None else {"AITER_GPT_OSS_FC1_WIDE_N": value}
        )
    )
    exec(compile(ast.Module(body=[flag], type_ignores=[]), WRAPPER, "exec"), namespace)
    assert namespace["_GPT_OSS_FC1_WIDE_N"] is expected
