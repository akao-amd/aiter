# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Execute public dispatch and restore complete B14 source contracts."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import pytest
import torch

from ow_bench.fc2_streamed_pair_x_dispatch import actual_wrapper
from ow_bench.fc2_streamed_pair_x_reference import PIN, PATHS

ROOT = Path(__file__).resolve().parents[1]
FLAG = "_FC2_STREAMED_PAIR_X"
FIELD = "FC2_STREAMED_PAIR_X"
SPARSE = {"SPARSE_ROW_WMMA", "SPARSE_ROW_EPILOGUE", "PACKED_EPILOGUE_STORE"}


def blob(path):
    return subprocess.check_output(["git", "show", PIN + ":" + path], cwd=ROOT)


class Restore(ast.NodeTransformer):
    def visit_Assign(self, node):
        if any(
            isinstance(t, ast.Name) and t.id in {FLAG, "down_tiles", "streamed_fc2"}
            for t in node.targets
        ):
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        test = ast.unparse(node.test)
        if test == FIELD:
            return [self.visit(item) for item in node.orelse]
        if test == "streamed_fc2" or test == "'down_row_tiles' in cfg":
            return None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        if node.args.args and node.args.args[-1].arg == FIELD:
            node.args.args.pop()
            node.args.defaults.pop()
        return node

    def visit_keyword(self, node):
        if node.arg == FIELD:
            return None
        if node.arg in SPARSE:
            assert isinstance(node.value, ast.BoolOp)
            node.value.values = [
                v for v in node.value.values if ast.unparse(v) != "apply_swiglu_matmul"
            ]
        return self.generic_visit(node)

    def visit_List(self, node):
        node.elts = [
            item
            for item in node.elts
            if not (isinstance(item, ast.Constant) and item.value == FIELD)
        ]
        return self.generic_visit(node)


@pytest.mark.parametrize("path", PATHS)
def test_complete_B14_source_restoration(path):
    current = (
        Restore().visit(ast.parse((ROOT / path).read_text()))
        if path != PATHS[2]
        else None
    )
    if current is not None:
        assert ast.dump(current, include_attributes=False) == ast.dump(
            ast.parse(blob(path)), include_attributes=False
        )
    else:
        current = json.loads((ROOT / path).read_bytes())
        original = json.loads(blob(path))
        for bucket in ("tiny", "small", "medium", "medium2", "large", "xlarge"):
            entry = current.pop("bm16_n2880_k1536_" + bucket)
            if bucket == "xlarge":
                assert entry.pop("down_row_tiles") == {
                    "factor": 2,
                    "block_n": 256,
                    "block_k": 256,
                    "num_buffers": 2,
                }
            assert entry == original["bm16_any"]
        assert current == original


@pytest.mark.parametrize(
    "value,expected",
    (
        (None, False),
        ("0", False),
        ("1", True),
        ("true", False),
        ("2", False),
        ("", False),
    ),
)
def test_default_flag(value, expected):
    node = next(
        n
        for n in ast.parse((ROOT / PATHS[1]).read_text()).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == FLAG for t in n.targets)
    )
    ns = dict(
        os=NS(
            environ=(
                {} if value is None else {"AITER_GPT_OSS_FC2_STREAMED_PAIR_X": value}
            )
        )
    )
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
        if k not in {FIELD, "ROW_TILE_FACTOR", "BLOCK_M"}
    }


@pytest.mark.parametrize("fc1", (False, True))
@pytest.mark.parametrize("enabled", (False, True))
def test_remaining_launch_metadata_and_immutable_config(fc1, enabled):
    call, _, config, _ = actual_wrapper()
    baseline, _, _, _ = actual_wrapper(
        source=blob(PATHS[1]).decode(), kernel_source=blob(PATHS[0]).decode()
    )
    before = deepcopy(config)
    row, original = call(fc1=fc1, streamed_pair=enabled), baseline(fc1=fc1)
    assert signature(row) == signature(original)
    selected = enabled and not fc1
    assert row.get(FIELD, False) is selected
    assert row["BLOCK_M"] == (32 if fc1 or selected else 16)
    assert row["ROW_TILE_FACTOR"] == (2 if fc1 or selected else 1)
    assert config == before


@pytest.mark.parametrize("batch", (1, 4, 8, 24, 44, 48, 84, 88, 167, 168, 169, 192))
def test_real_batch_dispatch(batch):
    call, _, _, _ = actual_wrapper()
    assert call(batch=batch, fc1=False, streamed_pair=True)[FIELD] is (batch == 168)


@pytest.mark.parametrize("name", ("hist", "token_offs_pad", "block_pid_map"))
@pytest.mark.parametrize("dtype", (torch.int64, torch.uint32, torch.float32))
def test_wrong_metadata_dtype(name, dtype):
    call, _, _, _ = actual_wrapper()
    row = call(
        fc1=False,
        streamed_pair=True,
        metadata_override={name: torch.empty(162, dtype=dtype, device="meta")},
    )
    assert row[FIELD] is False and row["ROW_TILE_FACTOR"] == 1


@pytest.mark.parametrize("metadata", (False, True))
def test_metadata_present(metadata):
    call, _, _, _ = actual_wrapper()
    assert call(fc1=False, streamed_pair=True, metadata=metadata)[FIELD] is metadata


@pytest.mark.parametrize(
    "options",
    (
        {"zero_padded_K": None},
        {"zero_padded_K": 1408},
        {"out_dtype": torch.float32},
        {"gate_valid": torch.empty(672, dtype=torch.bool, device="meta")},
        {"gammas": None},
    ),
)
def test_contract(options):
    call, _, _, _ = actual_wrapper()
    selected = call(fc1=False, streamed_pair=True, options=options)[FIELD]
    assert selected is ("gammas" in options)


@pytest.mark.parametrize(
    "key,value",
    (
        ("xcd_swizzle", 4),
        ("num_buffers", 1),
        ("block_n", 128),
        ("num_warps", 8),
        ("block_k", 128),
        ("down_row_tiles", None),
        ("down_row_tiles", {}),
        ("down_row_tiles", {"factor": 1}),
        ("down_row_tiles", {"factor": True}),
    ),
)
def test_ineligible_geometry(key, value):
    call, _, _, _ = actual_wrapper()
    assert (
        call(
            fc1=False,
            streamed_pair=True,
            config_override=lambda c: dict(c) | {key: value},
        )[FIELD]
        is False
    )
