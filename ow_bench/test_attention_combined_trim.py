"""BRIEF.md v1 + Amendment1: exact combined outputs, partials and replay gates."""

import ast
import hashlib
import json
import os
from contextlib import ExitStack
import importlib
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest
import torch

from ow_bench import attention_combined_trim as screen
from ow_bench import attention_page_layout_fixture as fm


def cpu_fixture():
    with ExitStack() as stack:
        for name in ("full", "randn", "tensor", "arange"):
            original = getattr(torch, name)

            def on_cpu(*args, _original=original, **kw):
                kw["device"] = "cpu"
                return _original(*args, **kw)

            stack.enter_context(patch.object(torch, name, on_cpu))
        return fm.make_fixture(fm.Spec("cpu", 48, 2, 65, 129, 16))


def kwargs(fixture):
    return {
        name: fixture["call"][field]
        for name, field in (
            ("query_ptr", "q"),
            ("key_cache_ptr", "k"),
            ("value_cache_ptr", "v"),
            ("block_tables_ptr", "block_table"),
            ("seq_lens_ptr", "seqused_k"),
        )
    }


@pytest.mark.parametrize("selected", screen.VARIANTS)
def test_cpu_owned_hook_keeps_every_input(selected):
    fixture = cpu_fixture()
    original = kwargs(fixture)
    owned, changed = screen.rewrite_launch([fixture], selected, original)
    assert owned is fixture
    assert all(changed[n] is value for n, value in original.items())
    assert "COMBINED_MODE" not in original
    assert changed.get("COMBINED_MODE") == screen.MODES.get(selected)


@pytest.mark.parametrize(
    "field",
    (
        "query_ptr",
        "key_cache_ptr",
        "value_cache_ptr",
        "block_tables_ptr",
        "seq_lens_ptr",
    ),
)
def test_cpu_unowned_pointer_alias_rejected(field):
    fixture = cpu_fixture()
    original = kwargs(fixture)
    original[field] = original[field].view_as(original[field])
    with pytest.raises(AssertionError):
        screen.rewrite_launch([fixture], "combined", original)


@pytest.mark.parametrize("length", (1, 63, 64, 65, 129, 2049))
def test_cpu_partial_reads_exclude_inactive_segments(length):
    fixture = {
        "spec": fm.Spec("partial", 48, 2, length, length, 4096),
        "call": {"seqused_k": torch.tensor([length, 1] + [0] * 46)},
    }
    split = fixture["spec"].split
    tensors = (
        torch.full((48, 32, split, 64), float("nan")),
        torch.full((48, 32, split), float("nan")),
        torch.full((48, 32, split), float("nan")),
    )
    written = 0
    for row, n in enumerate(fixture["call"]["seqused_k"].tolist()):
        tiles = (n + split * 64 - 1) // (split * 64)
        for segment in range(split):
            if segment * tiles * 64 < n:
                for value in tensors:
                    value[row, :, segment] = row * split + segment
                written += 1
    result = screen.snapshot_partials(fixture, [tensors])
    assert [value.numel() for value in result] == [
        written * 32 * 64,
        written * 32,
        written * 32,
    ]
    assert all(bool(torch.isfinite(value).all()) for value in result)


def test_cpu_mode_zero_body_is_b12():
    root = Path(__file__).resolve().parents[1]
    baseline = subprocess.check_output(
        [
            "git",
            "show",
            fm.BASELINE
            + ":aiter/ops/triton/_triton_kernels/attention/unified_attention.py",
        ],
        cwd=root,
        text=True,
    )
    original = next(
        node
        for node in ast.parse(baseline).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "kernel_unified_attention_decode_2h"
    )
    candidate = next(
        node
        for node in ast.parse(
            (root / "ow_bench/attention_combined_trim_kernel.py").read_text()
        ).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "kernel_unified_attention_combined_trim"
    )

    class ModeZero(ast.NodeTransformer):
        def visit_If(self, node):
            if "COMBINED_MODE" in ast.unparse(node.test):
                return self.generic_visit(
                    ast.Module(body=node.orelse, type_ignores=[])
                ).body
            return self.generic_visit(node)

    candidate = ModeZero().visit(candidate)
    candidate.body = [
        node
        for node in candidate.body
        if not (
            isinstance(node, ast.Expr)
            and "tl.static_assert(COMBINED_MODE" in ast.unparse(node)
        )
    ]
    candidate.name = original.name
    candidate.args.args = [
        arg for arg in candidate.args.args if arg.arg != "COMBINED_MODE"
    ]
    candidate.decorator_list = original.decorator_list
    assert ast.dump(candidate, include_attributes=False) == ast.dump(
        original, include_attributes=False
    )
    from ow_bench.attention_combined_trim import PRODUCTION

    for name in PRODUCTION:
        assert (root / name).read_bytes() == subprocess.check_output(
            ["git", "show", fm.BASELINE + ":" + name], cwd=root
        )


def test_cpu_replay_guard_allows_only_declared_query_mutation():
    fixture = cpu_fixture()
    query = fixture["call"]["q"].view(torch.uint8)
    query.bitwise_xor_(0x80)
    with pytest.raises(AssertionError):
        screen.sync_content(fixture)
    screen.sync_content(fixture, q_changed=True)
    query.bitwise_xor_(0x80)
    screen.sync_content(fixture)
    fixture["q_pool"][0] = 0
    with pytest.raises(AssertionError):
        screen.sync_content(fixture, q_changed=True)


def test_cpu_mode_one_body_is_qualified_composition():
    """Prevent drift from the independently checked rescale and mask bodies."""
    root = Path(__file__).resolve().parents[1]
    reference = root / "ow_bench/attention_combined_trim_reference_kernel.py"
    assert (
        hashlib.sha256(reference.read_bytes()).hexdigest()
        == hashlib.sha256(
            subprocess.check_output(
                [
                    "git",
                    "show",
                    "7c19cbe3e0c0aa5c548475d117a7e322f856f8cc:ow_bench/attention_rescale_pair_kernel.py",
                ],
                cwd=root,
            )
        ).hexdigest()
    )

    def selected(data, name, control, mode):
        fn = next(
            n
            for n in ast.parse(data).body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )

        class Specialize(ast.NodeTransformer):
            def visit_If(self, node):
                names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
                if control in names:
                    assert names == {control}
                    value = eval(
                        compile(ast.Expression(node.test), "constexpr", "eval"),
                        {"__builtins__": {}, control: mode},
                    )
                    return self.visit(
                        ast.Module(
                            body=node.body if value else node.orelse, type_ignores=[]
                        )
                    ).body
                return self.generic_visit(node)

            def visit_Expr(self, node):
                if control in {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}:
                    assert (
                        isinstance(node.value, ast.Call)
                        and ast.unparse(node.value.func) == "tl.static_assert"
                    )
                    return None
                return self.generic_visit(node)

        fn = Specialize().visit(fn)
        fn.name = "producer"
        fn.decorator_list = []
        fn.args.args = [a for a in fn.args.args if a.arg != control]
        return fn

    old = selected(
        reference.read_text(),
        "kernel_unified_attention_rescale_pair",
        "RESCALE_MODE",
        2,
    )
    loop = next(n for n in old.body if isinstance(n, ast.For))
    old.body.insert(
        old.body.index(loop), ast.parse("num_full_tiles = seq_len // TILE").body[0]
    )
    masks = [
        n
        for n in loop.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "(j + 1) * TILE > seq_len"
    ]
    assert len(masks) == 1
    masks[0].test = ast.parse("j == num_full_tiles", mode="eval").body
    new = selected(
        (root / "ow_bench/attention_combined_trim_kernel.py").read_text(),
        "kernel_unified_attention_combined_trim",
        "COMBINED_MODE",
        1,
    )
    assert ast.dump(old, include_attributes=False) == ast.dump(
        new, include_attributes=False
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Controller GPU only")
@pytest.mark.parametrize("selected", screen.VARIANTS[1:])
@pytest.mark.parametrize("fmt", ("bf16", "fp8-shift4"))
@pytest.mark.parametrize(
    "spec", (fm.PRIMARY, fm.SECONDARY, *fm.edge_specs()), ids=lambda spec: spec.name
)
def test_gpu_exact_served_partials_and_content_replay(spec, fmt, selected, request):
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    fixture = fm.make_fixture(spec, fmt=fmt)
    result = screen.validate_fixture(ua, fixture, selected)
    assert (
        result["stock_candidate_bytes_exact"] and result["active_fp32_partials_exact"]
    )
    assert len(result["active_partial_elements"]) == 3
    assert all(n > 0 for n in result["active_partial_elements"])
    assert result["graphs_exact"] and result["guards_intact"]
    record_result(result, request.node.nodeid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Controller GPU only")
@pytest.mark.parametrize("selected", ("combined",))
@pytest.mark.parametrize("length", (63, 64, 65, 127, 129))
def test_gpu_odd_tail_exact(length, selected, request):
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    spec = fm.Spec("odd-tail", 168, 3, length, 2049, 8192, sink="none")
    fixture = fm.make_fixture(spec, fmt="bf16")
    result = screen.validate_fixture(ua, fixture, selected)
    assert (
        result["stock_candidate_bytes_exact"] and result["active_fp32_partials_exact"]
    )
    record_result(result, request.node.nodeid)


def record_result(result, test_id):
    out = Path(os.environ["CODEXA_REQ29_OUT"])
    phase = os.environ["CODEXA_REQ29_PHASE"]
    assert phase in ("first", "full")
    root = Path(__file__).resolve().parents[1]
    result.update(
        test_id=test_id,
        phase=phase,
        aiter_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        kernel_sha256=hashlib.sha256(
            (root / "ow_bench/attention_combined_trim_kernel.py").read_bytes()
        ).hexdigest(),
        numerical_bounds_changed=False,
        nomination_allowed=False,
    )
    with (out / ("validation_" + phase + ".jsonl")).open("a") as stream:
        stream.write(json.dumps(result, allow_nan=False) + "\n")
