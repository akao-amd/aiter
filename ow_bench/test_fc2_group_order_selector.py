# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Real public-wrapper dispatch and complete B13 source restoration."""
import ast
from copy import deepcopy
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import pytest
import torch

from ow_bench.fc2_group_order_dispatch import actual_wrapper
from ow_bench.fc2_group_order_reference import PIN, PATHS
from ow_bench.routing_histogram_replay import dataset

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {"FC2_ROW_GROUP", "FC2_STATIC_GRID"}
FLAG = "_GPT_OSS_FC2_GROUP_ORDER"


def blob(path):
    return subprocess.check_output(["git", "show", PIN + ":" + path], cwd=ROOT)


class Restore(ast.NodeTransformer):
    def visit_Assign(self, node):
        if any(
            isinstance(t, ast.Name) and t.id in {FLAG, "fc2_row_group"}
            for t in node.targets
        ):
            return None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        while node.args.args and node.args.args[-1].arg in FIELDS | {"STATIC_GRID"}:
            node.args.args.pop()
            node.args.defaults.pop()
        return node

    def visit_keyword(self, node):
        return None if node.arg in FIELDS else self.generic_visit(node)

    def visit_List(self, node):
        node.elts = [
            n
            for n in node.elts
            if not (isinstance(n, ast.Constant) and n.value in FIELDS)
        ]
        return self.generic_visit(node)

    def visit_If(self, node):
        text = ast.unparse(node.test)
        if FLAG in text or text in {"FC2_ROW_GROUP > 1", "'fc2_row_group' in cfg"}:
            return None
        if text == "STATIC_GRID[0] > 0 and STATIC_GRID[1] > 0":
            assert len(node.orelse) == 7
            return [self.visit(n) for n in node.orelse]
        return self.generic_visit(node)

    def visit_Call(self, node):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "pid_grid"
            and len(node.args) == 4
            and ast.unparse(node.args[3]) == "FC2_ROW_GROUP"
        ):
            node.args[3] = ast.Constant(value=1)
            node.keywords = []
        return self.generic_visit(node)


@pytest.mark.parametrize("path", (PATHS[0], PATHS[1], PATHS[3]))
def test_complete_B13_AST_restoration(path):
    current = Restore().visit(ast.parse((ROOT / path).read_text()))
    # The helper docstring gains one optional argument description.
    if path == PATHS[3]:
        for node in ast.walk(current):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value = node.value.replace(
                    "\n        - STATIC_GRID: optional static (M, N) extent for grouped launches",
                    "",
                )
    assert ast.dump(current, include_attributes=False) == ast.dump(
        ast.parse(blob(path)), include_attributes=False
    )


def test_shape_config_preserves_all_B13_values():
    import json

    old = json.loads(blob(PATHS[2]))
    current = json.loads((ROOT / PATHS[2]).read_text())
    entry = current.pop("bm16_n2880_k1536_xlarge")
    assert entry.pop("fc2_row_group") == 2
    for bucket in ("tiny", "small", "medium", "medium2", "large"):
        assert current.pop("bm16_n2880_k1536_" + bucket) == old["bm16_any"]
    assert entry == old["bm16_any"] and current == old


def test_default_flag():
    tree = ast.parse((ROOT / PATHS[1]).read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == FLAG for t in n.targets)
    )
    for value, expected in (
        (None, False),
        ("0", False),
        ("1", True),
        ("true", False),
        ("2", False),
        ("", False),
    ):
        env = {} if value is None else {"AITER_GPT_OSS_FC2_GROUP_ORDER": value}
        ns = dict(os=NS(environ=env))
        exec(compile(ast.Module(body=[node], type_ignores=[]), "flag", "exec"), ns)
        assert ns[FLAG] is expected


def signature(row):
    return {
        k: (
            (str(v.dtype), tuple(v.shape), tuple(v.stride()))
            if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in row.items()
        if k not in FIELDS
    }


@pytest.mark.parametrize("fc1", (False, True))
@pytest.mark.parametrize("enabled", (False, True))
def test_remaining_launch_metadata_exact_and_config_immutable(fc1, enabled):
    call, _, config, _ = actual_wrapper()
    baseline, _, _, _ = actual_wrapper(
        source=blob(PATHS[1]).decode(), kernel_source=blob(PATHS[0]).decode()
    )
    before = deepcopy(config)
    row = call(fc1=fc1, group_order=enabled)
    assert signature(row) == signature(baseline(fc1=fc1))
    grouped = enabled and not fc1
    assert row["FC2_ROW_GROUP"] == (2 if grouped else 1)
    assert row["FC2_STATIC_GRID"] == ((162, 12) if grouped else (0, 0))
    assert config == before


@pytest.mark.parametrize("batch", (1, 4, 8, 24, 44, 48, 84, 88, 167, 168, 169, 192))
def test_real_batch_dispatch(batch):
    call, _, _, _ = actual_wrapper()
    assert call(batch=batch, fc1=False, group_order=True)["FC2_ROW_GROUP"] == (
        2 if batch == 168 else 1
    )


@pytest.mark.parametrize("metadata", (False, True))
def test_metadata_present(metadata):
    call, _, _, _ = actual_wrapper()
    assert call(fc1=False, group_order=True, metadata=metadata)["FC2_ROW_GROUP"] == (
        2 if metadata else 1
    )


@pytest.mark.parametrize("name", ("hist", "token_offs_pad", "block_pid_map"))
@pytest.mark.parametrize("dtype", (torch.int64, torch.uint32, torch.float32))
def test_wrong_metadata_dtype(name, dtype):
    call, _, _, _ = actual_wrapper()
    row = call(
        fc1=False,
        group_order=True,
        metadata_override={name: torch.empty(162, dtype=dtype, device="meta")},
    )
    assert row["FC2_ROW_GROUP"] == 1 and row["FC2_STATIC_GRID"] == (0, 0)


@pytest.mark.parametrize(
    "options",
    (
        {"zero_padded_K": None},
        {"zero_padded_K": 1408},
        {"out_dtype": torch.float32},
        {"gate_valid": torch.empty(672, dtype=torch.bool, device="meta")},
    ),
)
def test_ineligible_contract(options):
    call, _, _, _ = actual_wrapper()
    assert call(fc1=False, group_order=True, options=options)["FC2_ROW_GROUP"] == 1


@pytest.mark.parametrize(
    "key,value",
    (
        ("xcd_swizzle", 4),
        ("num_buffers", 1),
        ("block_n", 128),
        ("num_warps", 8),
        ("block_k", 128),
        ("fc2_row_group", True),
        ("fc2_row_group", 0),
    ),
)
def test_ineligible_geometry_and_types(key, value):
    call, _, _, _ = actual_wrapper()
    assert (
        call(
            fc1=False,
            group_order=True,
            config_override=lambda c: dict(c) | {key: value},
        )["FC2_ROW_GROUP"]
        == 1
    )


def helper(source):
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "pid_grid"
    )
    fn.decorator_list = []
    ns = dict(
        tl=NS(
            constexpr=int,
            static_assert=lambda x: (
                None if x else (_ for _ in ()).throw(AssertionError())
            ),
            assume=lambda x: None,
        )
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "pid", "exec"), ns)
    return ns["pid_grid"]


@pytest.mark.parametrize("m", (1, 2, 3, 7, 8, 9, 13, 16, 17, 31, 32, 33, 162))
@pytest.mark.parametrize("n", (1, 3, 7, 12))
@pytest.mark.parametrize("group", (1, 2, 3, 4, 8, 16))
def test_shared_helper_all_tails_and_default(m, n, group):
    old = helper(blob(PATHS[3]).decode())
    new = helper((ROOT / PATHS[3]).read_text())
    baseline = [old(p, m, n, group) for p in range(m * n)]
    assert sorted(baseline) == [(mm, nn) for mm in range(m) for nn in range(n)]
    assert [new(p, m, n, group) for p in range(m * n)] == baseline
    assert [new(p, m, n, group, STATIC_GRID=(m, n)) for p in range(m * n)] == baseline


def test_all_measured_maps_have_same_coordinate_owners():
    old = helper(blob(PATHS[3]).decode())
    new = helper((ROOT / PATHS[3]).read_text())
    observations, _ = dataset()
    coordinate_set = {(m, n) for m in range(162) for n in range(12)}
    ordered = [new(p, 162, 12, 2, STATIC_GRID=(162, 12)) for p in range(1944)]
    assert set(ordered) == coordinate_set and len(ordered) == len(set(ordered))
    for row in observations:
        mapping = [
            (e, b) for e, c in enumerate(row["counts"]) for b in range((c + 15) // 16)
        ]
        active = len(mapping)
        mapping += [None] * (162 - active)
        baseline = {
            (mapping[m], n)
            for p in range(1944)
            for m, n in [old(p, 162, 12, 1)]
            if mapping[m] is not None
        }
        grouped = {(mapping[m], n) for m, n in ordered if mapping[m] is not None}
        assert grouped == baseline and len(grouped) == active * 12
