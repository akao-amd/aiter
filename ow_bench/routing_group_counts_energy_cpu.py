# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""CPU regression for actual energy measure/save closures and JSON accounting.

Timing events and capture are substituted. This checks scalar accounting and
serialization, not GPU correctness, power sampling, graph execution or speed.
"""

import argparse
import ast
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


def check(source, *, expect_legacy_failure=False, group8_reductions=False):
    tree = ast.parse(source.read_text())
    closures = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in ("measure", "save")
    ]
    assert {node.name for node in closures} == {"measure", "save"}
    cases, legacy_failures = [], []
    with tempfile.TemporaryDirectory(
        prefix="codexB_routing_energy_json_", dir="/tmp"
    ) as temporary:
        output = Path(temporary) / "energy.jsonl"
        for mode in (0, 8, 32):
            for sample_count in (1, 2, 5):
                for pattern in ("random", "concentrated"):
                    references = [
                        torch.full((2,), bank + 1, dtype=torch.float32)
                        for bank in range(4)
                    ]
                    count_shape = (21, 16) if mode == 8 else (6, 32)
                    counts = [
                        torch.full(count_shape, bank + 1, dtype=torch.uint32)
                        for bank in range(4)
                    ]
                    captures, comparisons, events, graphs = [], [], [], []

                    class Clock:
                        def __init__(self):
                            self.iteration = 0
                            self.epoch_calls = 0

                        def monotonic(self):
                            index = self.iteration
                            self.iteration += 1
                            return (
                                100
                                if index == 0
                                else 100 + (index - 1) * 8 / sample_count
                            )

                        def time(self):
                            value = 1000 + self.epoch_calls * 8
                            self.epoch_calls += 1
                            return value

                    class Event:
                        def __init__(self, *, enable_timing):
                            assert enable_timing is True
                            self.recorded = self.synchronized = False
                            self.index = len(events)
                            events.append(self)

                        def record(self):
                            self.recorded = True

                        def synchronize(self):
                            assert self.recorded
                            self.synchronized = True

                        def elapsed_time(self, end):
                            assert self.recorded and end.synchronized
                            return 25.6 * (self.index // 2 + 1)

                    class Graph:
                        def __init__(self):
                            self.replays = 0
                            self.reset_called = False
                            graphs.append(self)

                        def replay(self):
                            self.replays += 1

                        def reset(self):
                            self.reset_called = True

                    def exact(actual, expected):
                        assert torch.equal(actual, expected)
                        comparisons.append((str(actual.dtype), list(actual.shape)))

                    @contextmanager
                    def configured(selected):
                        assert selected == mode
                        yield lambda: dict(
                            routing_audit=dict(group_rows=mode),
                            gemm_audit=dict(fc1_launches=36, fc2_launches=36),
                        ), NS(count_buffers=[])

                    def capture(selected_pattern, selected_mode, audit):
                        assert selected_pattern == pattern and selected_mode == mode
                        captures.append((selected_pattern, selected_mode))
                        buffers = (
                            [count.clone() for count in counts] * 8 if mode else []
                        )
                        audit.count_buffers.extend(buffers)
                        return (
                            Graph(),
                            [value.clone() for value in references] * 8,
                            buffers,
                        )

                    namespace = dict(
                        args=NS(
                            output=output,
                            bitmap_counts=True,
                            group8_reductions=group8_reductions,
                        ),
                        front=NS(_FUSED_GATHER_QUANT=True, _KERNEL_GATHER=False),
                        json=json,
                        torch=torch,
                        statistics=statistics,
                        time=Clock(),
                        configured=configured,
                        capture=capture,
                        exact=exact,
                        gate=NS(exact=exact),
                        pool=4,
                        stock={pattern: references},
                        packed_references={(pattern, mode): counts},
                    )
                    exec(
                        compile(
                            ast.Module(body=closures, type_ignores=[]),
                            str(source),
                            "exec",
                        ),
                        namespace,
                    )
                    phase = f"{pattern}_m{mode}_n{sample_count}"
                    with patch.object(torch.cuda, "Event", Event), redirect_stdout(
                        io.StringIO()
                    ):
                        result = namespace["measure"](pattern, mode, phase)
                        triple = dict(
                            brief="v1 + Amendment1",
                            kind="energy_timing",
                            a_before=result,
                            b_fused=result,
                            a_after=result,
                        )
                        if expect_legacy_failure and mode:
                            assert isinstance(result["calls"], torch.Tensor)
                            try:
                                namespace["save"](triple)
                            except TypeError as error:
                                assert "Tensor is not JSON serializable" in str(error)
                                legacy_failures.append(phase)
                            else:
                                raise AssertionError(
                                    "Original tensor-call bug not reproduced"
                                )
                            continue
                        assert (
                            type(result["calls"]) is int
                            and result["calls"] == sample_count * 256
                        )
                        assert result["calls_per_sample"] == 256
                        assert result.get("group8_reductions", False) is (
                            group8_reductions and mode == 8
                        )
                        expected_samples = [
                            100.0 * (index + 1) for index in range(sample_count)
                        ]
                        assert len(result["samples_us"]) == sample_count
                        assert all(
                            math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9)
                            for actual, expected in zip(
                                result["samples_us"], expected_samples, strict=True
                            )
                        )
                        assert math.isclose(
                            result["median_us"],
                            statistics.median(expected_samples),
                            rel_tol=0,
                            abs_tol=1e-9,
                        )
                        assert (
                            abs(
                                result["gpu_ms"]
                                - sum(
                                    25.6 * (index + 1) for index in range(sample_count)
                                )
                            )
                            < 1e-9
                        )
                        namespace["save"](triple)
                        roundtrip = json.loads(json.dumps(result))
                        assert (
                            type(roundtrip["calls"]) is int
                            and roundtrip["calls"] == sample_count * 256
                        )
                    assert captures == [(pattern, mode)] and len(graphs) == 1
                    assert (
                        graphs[0].reset_called and graphs[0].replays == sample_count * 8
                    )
                    assert len(comparisons) == 32 + (32 if mode else 0)
                    cases.append(
                        dict(
                            mode=mode,
                            pattern=pattern,
                            samples=sample_count,
                            calls=result["calls"],
                            json_roundtrip=True,
                        )
                    )
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        expected_rows = 36 + len(cases)
        assert len(rows) == expected_rows
        assert sum(row.get("kind") == "energy_timing" for row in rows) == len(cases)
        assert len(cases) == (6 if expect_legacy_failure else 18)
        assert len(legacy_failures) == (12 if expect_legacy_failure else 0)
    return dict(
        brief="v1 + Amendment1",
        status="pass",
        source=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        actual_measure_cases=len(cases),
        group8_reductions=group8_reductions,
        serialized_rows=expected_rows,
        legacy_tensor_failures=legacy_failures,
        cases=cases,
        caveat=__doc__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).with_name("routing_group_counts_energy.py"),
    )
    parser.add_argument("--expect-legacy-failure", action="store_true")
    parser.add_argument("--group8-reductions", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError("Preserve earlier evidence")
    result = check(
        args.source,
        expect_legacy_failure=args.expect_legacy_failure,
        group8_reductions=args.group8_reductions,
    )
    if args.output:
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in ("cases", "caveat")
            }
        )
    )


if __name__ == "__main__":
    main()
