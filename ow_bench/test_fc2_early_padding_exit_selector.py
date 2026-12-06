# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Actual public-wrapper selectors, metadata typing and unchanged B13 launch ABI."""
import ast
from copy import deepcopy
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import pytest
import torch

from ow_bench.fc2_early_padding_exit_dispatch import actual_wrapper, source_hashes
from ow_bench.fc2_early_padding_exit_reference import PIN, PATHS
from ow_bench.routing_histogram_replay import dataset

ROOT = Path(__file__).resolve().parents[1]
FIELD = "FC2_EARLY_PADDING_EXIT"
FLAG = "_GPT_OSS_FC2_EARLY_PADDING_EXIT"


def blob(path):
    return subprocess.check_output(["git", "show", PIN + ":" + path], cwd=ROOT)


class Restore(ast.NodeTransformer):
    def visit_Assign(self, node):
        if any(isinstance(n, ast.Name) and n.id == FLAG for n in node.targets):
            return None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        if node.args.args and node.args.args[-1].arg == FIELD:
            node.args.args.pop()
            node.args.defaults.pop()
        return node

    def visit_keyword(self, node):
        return None if node.arg == FIELD else self.generic_visit(node)

    def visit_List(self, node):
        node.elts = [
            n
            for n in node.elts
            if not (isinstance(n, ast.Constant) and n.value == FIELD)
        ]
        return self.generic_visit(node)

    def visit_If(self, node):
        if isinstance(node.test, ast.Name) and node.test.id == FIELD:
            return None
        if (
            isinstance(node.test, ast.BoolOp)
            and isinstance(node.test.op, ast.Or)
            and ast.unparse(node.test) == "XCD_SWIZZLE != 1 or FC2_EARLY_PADDING_EXIT"
        ):
            node.test = node.test.values[0]
        return self.generic_visit(node)

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Or):
            node.values = [
                n
                for n in node.values
                if not (isinstance(n, ast.Name) and n.id == FIELD)
            ]
            if len(node.values) == 1:
                return node.values[0]
        return node


@pytest.mark.parametrize("path", PATHS[:2])
def test_complete_two_module_restoration_to_B13(path):
    restored = Restore().visit(ast.parse((ROOT / path).read_text()))
    assert ast.dump(restored, include_attributes=False) == ast.dump(
        ast.parse(blob(path)), include_attributes=False
    )


def test_config_and_default_flag():
    assert (ROOT / PATHS[2]).read_bytes() == blob(PATHS[2])
    assert len(source_hashes()) == 2
    tree = ast.parse((ROOT / PATHS[1]).read_text())
    flag = next(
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
        env = {} if value is None else {"AITER_GPT_OSS_FC2_EARLY_PADDING_EXIT": value}
        ns = dict(os=NS(environ=env))
        exec(compile(ast.Module(body=[flag], type_ignores=[]), "flag", "exec"), ns)
        assert ns[FLAG] is expected


def signature(row):
    return {
        k: (
            (str(v.dtype), tuple(v.shape), tuple(v.stride()))
            if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in row.items()
        if k != FIELD
    }


@pytest.mark.parametrize("fc1", (False, True))
@pytest.mark.parametrize("enabled", (False, True))
def test_complete_remaining_metadata_parity(fc1, enabled):
    call, _, cached, _ = actual_wrapper()
    baseline, _, _, _ = actual_wrapper(
        source=blob(PATHS[1]).decode(), kernel_source=blob(PATHS[0]).decode()
    )
    before = deepcopy(cached)
    row = call(fc1=fc1, early_padding_exit=enabled)
    assert signature(row) == signature(baseline(fc1=fc1))
    assert row[FIELD] is (enabled and not fc1)
    assert cached == before


@pytest.mark.parametrize("batch", (1, 4, 8, 24, 44, 48, 84, 88, 167, 168, 169, 192))
def test_real_batch_dispatch(batch):
    call, _, _, _ = actual_wrapper()
    assert call(batch=batch, fc1=False, early_padding_exit=True)[FIELD] is (
        batch == 168
    )


@pytest.mark.parametrize("metadata", (False, True))
def test_metadata_present(metadata):
    call, _, _, _ = actual_wrapper()
    assert (
        call(fc1=False, early_padding_exit=True, metadata=metadata)[FIELD] is metadata
    )


@pytest.mark.parametrize("name", ("hist", "token_offs_pad", "block_pid_map"))
@pytest.mark.parametrize("dtype", (torch.int64, torch.uint32, torch.float32))
def test_wrong_metadata_dtype(name, dtype):
    call, _, _, _ = actual_wrapper()
    row = call(
        fc1=False,
        early_padding_exit=True,
        metadata_override={name: torch.empty(162, dtype=dtype, device="meta")},
    )
    assert row[FIELD] is False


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
    assert call(fc1=False, early_padding_exit=True, options=options)[FIELD] is False


@pytest.mark.parametrize(
    "key,value",
    (
        ("xcd_swizzle", 4),
        ("num_buffers", 1),
        ("block_n", 128),
        ("num_warps", 8),
        ("block_k", 128),
    ),
)
def test_ineligible_geometry(key, value):
    call, _, _, _ = actual_wrapper()
    assert (
        call(
            fc1=False,
            early_padding_exit=True,
            config_override=lambda c: dict(c) | {key: value},
        )[FIELD]
        is False
    )


def test_all_measured_prefixes_preserve_actual_pid_order():
    path = ROOT / "aiter/ops/triton/_triton_kernels/common/pid_preprocessing.py"
    fn = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "pid_grid"
    )
    fn.decorator_list = []
    ns = dict(tl=NS(constexpr=int))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    pid_grid = ns["pid_grid"]
    observations, _ = dataset()
    cases = 0
    for row in observations:
        mapping = [
            (e, b) for e, c in enumerate(row["counts"]) for b in range((c + 15) // 16)
        ]
        active = len(mapping)
        assert 0 < active <= 162
        mapping += [None] * (162 - active)
        old, new = [], []
        for pid in range(162 * 12):
            m, n = pid_grid(pid, 162, 12, 1)
            if mapping[m] is not None:
                old.append((pid, mapping[m], n))
            if pid < active * 12:
                mm, nn = pid_grid(pid, active, 12, 1)
                assert (mm, nn) == (m, n) and mapping[mm] is not None
                new.append((pid, mapping[mm], nn))
            else:
                assert mapping[m] is None
            cases += 1
        assert old == new
    assert cases == 1399680
