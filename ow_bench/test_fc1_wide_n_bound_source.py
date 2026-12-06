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
        if isinstance(node.targets[0], ast.Name) and node.targets[0].id in (
            "_GPT_OSS_FC1_WIDE_N",
            "_FC1_WEIGHT_N_BOUND",
            "weight_n_limit",
            "wide_up_n_selected",
        ):
            self.edits[node.targets[0].id] += 1
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        if isinstance(node.test, ast.Name) and node.test.id == "WEIGHT_N_LIMIT":
            return None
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

    def visit_IfExp(self, node):
        if isinstance(node.test, ast.Name) and node.test.id == "WEIGHT_N_LIMIT":
            assert (
                ast.unparse(node.body) == "WEIGHT_N_LIMIT"
                and ast.unparse(node.orelse) == "N"
            )
            return node.orelse
        return self.generic_visit(node)

    def visit_Call(self, node):
        node.keywords = [k for k in node.keywords if k.arg != "WEIGHT_N_LIMIT"]
        return self.generic_visit(node)

    def visit_List(self, node):
        node.elts = [
            n
            for n in node.elts
            if not (isinstance(n, ast.Constant) and n.value == "WEIGHT_N_LIMIT")
        ]
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.name == "_moe_gemm_a8w4_decode":
            i = next(
                i for i, arg in enumerate(node.args.args) if arg.arg == "WEIGHT_N_LIMIT"
            )
            d = i - (len(node.args.args) - len(node.args.defaults))
            assert ast.literal_eval(node.args.defaults[d]) == 0
            del node.args.args[i]
            del node.args.defaults[d]
        return self.generic_visit(node)


def test_complete_wrapper_restores_B12():
    restore = Restore()
    source = ast.parse((ROOT / WRAPPER).read_bytes())
    assert (
        sum(
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id == "wide_up_n_selected"
            for n in ast.walk(source)
        )
        == 2
    )
    actual = restore.visit(source)
    assert ast.dump(actual, include_attributes=False) == ast.dump(
        ast.parse(original(WRAPPER)), include_attributes=False
    )
    assert restore.edits == dict(
        _GPT_OSS_FC1_WIDE_N=1,
        _FC1_WEIGHT_N_BOUND=1,
        weight_n_limit=1,
        wide_up_n_selected=1,
        selector=1,
        getter=1,
    )


def test_shader_AST_restores_B12():
    assert ast.dump(
        Restore().visit(ast.parse((ROOT / KERNEL).read_bytes())),
        include_attributes=False,
    ) == ast.dump(ast.parse(original(KERNEL)), include_attributes=False)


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
    "name,env",
    (
        ("_GPT_OSS_FC1_WIDE_N", "AITER_GPT_OSS_FC1_WIDE_N"),
        ("_FC1_WEIGHT_N_BOUND", "AITER_GPT_OSS_FC1_WEIGHT_N_BOUND"),
    ),
)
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
def test_feature_environment_defaults_off(name, env, value, expected):
    flag = next(
        n
        for n in ast.parse((ROOT / WRAPPER).read_bytes()).body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == name
    )
    namespace = dict(os=SimpleNamespace(environ={} if value is None else {env: value}))
    exec(compile(ast.Module(body=[flag], type_ignores=[]), WRAPPER, "exec"), namespace)
    assert namespace[name] is expected
