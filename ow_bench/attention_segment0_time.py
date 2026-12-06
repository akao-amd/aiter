"""BRIEF v1 + Amendment1: private 1x no-zero time and native identity screen."""

import argparse
import ast
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics


TIME_LIMIT = 0.03
BRIEF = "v1 + Amendment1"
STOCK = "aiter/ops/triton/_triton_kernels/attention/unified_attention.py"
CANDIDATE = "ow_bench/attention_zero_v_prefetch_kernel.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def function(path, name):
    return next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


def source_loops(root):
    stock = function(root / STOCK, "kernel_unified_attention_decode_2h")
    hybrid = function(root / CANDIDATE, "_kernel_attention_zero_v_prefetch")
    stock_loop = next(n for n in stock.body if isinstance(n, ast.For))
    dispatch = [
        n
        for n in hybrid.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "segm_idx == 0" and n.orelse
    ]
    assert len(dispatch) == 1
    assert len(dispatch[0].orelse) == 1
    later = dispatch[0].orelse[0]
    assert isinstance(later, ast.For)
    assert ast.dump(later, include_attributes=False) == ast.dump(
        stock_loop, include_attributes=False
    )
    return stock_loop, later


def loop_instructions(text, basename, loop):
    """Keep emitted operands and register numbers; do not normalize instructions."""
    files = {}
    for line in text.splitlines():
        match = re.match(r'\s*\.file\s+(\d+)\s+"([^"]+)"(?:\s+"([^"]+)")?', line)
        if match:
            name = match[3] or match[2]
            if Path(name).name == basename:
                files[int(match[1])] = name
    assert len(files) == 1, (basename, files)
    selected = next(iter(files))
    location = None
    instructions = []
    for line in text.splitlines():
        loc = re.match(r"\s*\.loc\s+(\d+)\s+(\d+)\s+(\d+)", line)
        if loc:
            location = (int(loc[1]), int(loc[2]))
        if (
            location is not None
            and location[0] == selected
            and loop.lineno <= location[1] <= loop.end_lineno
        ):
            instruction = line.strip().split(";", 1)[0].rstrip()
            if re.match(
                r"(?:s_|v_|ds_|global_|buffer_|flat_)[a-z0-9_]+(?:\s|$)", instruction
            ):
                instructions.append(instruction)
    assert instructions, (basename, loop.lineno, loop.end_lineno)
    return instructions


def native_comparison(root, native_root, native):
    stock_loop, later = source_loops(root)
    values = []
    for role, path, loop in (
        ("stock-producer", STOCK, stock_loop),
        ("candidate", CANDIDATE, later),
    ):
        row = native[role]
        for name, digest in row["artifacts"].items():
            assert Path(name).name == name and sha(native_root / name) == digest
        assembly_name = next(n for n in row["artifacts"] if n.endswith(".amdgcn"))
        text = (native_root / assembly_name).read_text()
        values.append(loop_instructions(text, Path(path).name, loop))
    stock, candidate = values
    same_text = stock == candidate
    first = next((i for i, (a, b) in enumerate(zip(stock, candidate)) if a != b), None)
    if first is None and len(stock) != len(candidate):
        first = min(len(stock), len(candidate))
    return dict(
        later_loop_source_AST_exact=True,
        instruction_operands_normalized=False,
        source_qualified_loop_instruction_text_exact=same_text,
        # Text equality does not establish code bytes/relocations or register
        # allocation outside this region. Do not grant the stronger policy.
        segments_ge1_ISA_byte_identical_proven=False,
        stock_instructions=len(stock),
        candidate_instructions=len(candidate),
        first_difference=first,
        stock_at_difference=stock[first : first + 4] if first is not None else [],
        candidate_at_difference=(
            candidate[first : first + 4] if first is not None else []
        ),
        stock_text_sha256=hashlib.sha256("\n".join(stock).encode()).hexdigest(),
        candidate_text_sha256=hashlib.sha256("\n".join(candidate).encode()).hexdigest(),
    )


def classify(phases):
    assert len(phases) == 6
    assert [p["role"] for p in phases] == [
        "stock-before",
        "stock-null",
        "stock-after",
        "stock-before",
        "candidate",
        "stock-after",
    ]
    for p in phases:
        samples = p["us"]
        assert len(samples) == 6 and all(math.isfinite(x) and x > 0 for x in samples)
        median = statistics.median(samples)
        p["timing_usable"] = all(0.8 <= x / median <= 1.2 for x in samples)
        p["mean_us"] = statistics.mean(samples)
    result = []
    for offset in (0, 3):
        before, middle, after = phases[offset : offset + 3]
        stock = (before["mean_us"] + after["mean_us"]) / 2
        result.append(
            dict(
                usable=all(p["timing_usable"] for p in phases[offset : offset + 3]),
                cost_fraction=middle["mean_us"] / stock - 1,
                drift_fraction=abs(after["mean_us"] / before["mean_us"] - 1),
            )
        )
    noise = 2 * max(
        abs(result[0]["cost_fraction"]), *(r["drift_fraction"] for r in result)
    )
    passed = (
        all(r["usable"] and r["drift_fraction"] <= 0.03 for r in result)
        and noise <= 0.02
        and result[1]["cost_fraction"] + noise <= TIME_LIMIT
    )
    return dict(
        null=result[0],
        hybrid=result[1],
        doubled_noise=noise,
        no_zero_time_pass=passed,
        fixed_time_limit=TIME_LIMIT,
    )


def save(path, record):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def review(root):
    from ow_bench.check_attention_v_device_revocation_result import (
        check_native,
        check_numerics,
    )

    identity = json.loads((root / "runtime_identity.json").read_text())
    assert (
        sha(Path(__file__))
        == identity["time_source_hashes"]["ow_bench/attention_segment0_time.py"]
    )
    record = json.loads((root / "time_screen.json").read_text())
    assert record["completed"] is True and record["time_only"] is True
    assert record["source_sha256"] == sha(Path(__file__))
    assert record["measured_energy"] is record["writer_debit_included"] is False
    assert record["paired_request_allowed"] is record["nomination_allowed"] is False
    unit_result = json.loads((root / "unit_result.json").read_text())
    assert unit_result["completed"] is True and unit_result["full_tests"] == 42
    assert len(record["contexts"]) == 4
    assert {
        (c["slots"], c["live"], c["context"], c["split"], c["format"])
        for c in record["contexts"]
    } == {
        (168, 168, 32768, 2, "bf16"),
        (168, 168, 32768, 2, "fp8-shift4"),
        (48, 44, 131072, 8, "bf16"),
        (48, 44, 131072, 8, "fp8-shift4"),
    }
    keys = set()
    for context in record["contexts"]:
        assert context["Q_K_sink_zero"] is context["owner_live"] is True
        assert (
            context["zero_P_pages"] == 0 and context["writer_debit_included"] is False
        )
        assert set(context["later_partial_bytes_exact"]) == {
            "segm_output_ptr",
            "segm_max_ptr",
            "segm_expsum_ptr",
        }
        assert all(
            value is True for value in context["later_partial_bytes_exact"].values()
        )
        assert len(context["rounds"]) == 2
        eager = json.loads(
            (root / "time_checks" / (context["key"] + ".json")).read_text()
        )
        assert context["native_comparison"] == native_comparison(
            Path.cwd(),
            root / "native",
            {
                "stock-producer": eager["native"][0],
                "candidate": eager["native"][2],
            },
        )
        keys.add(context["key"])
        for index, round_row in enumerate(context["rounds"]):
            assert round_row["round"] == index
            assert round_row["verdict"] == classify(round_row["phases"])
            for phase_id, phase in enumerate(round_row["phases"]):
                assert phase["inner"] > 0 and phase["calls_per_graph"] == 8
                assert phase["later_partial_bytes_exact"] is True
                assert type(phase["output_bytes_exact"]) is bool
                keys.add(context["key"] + "_r" + str(index) + "_p" + str(phase_id))
    paths = list((root / "time_checks").glob("*.json"))
    assert len(keys) == 52 and {p.stem for p in paths} == keys
    partial_flags = []
    for path in paths:
        row = json.loads(path.read_text())
        assert not check_numerics(row, path.stem)
        for native in row["native"]:
            check_native(root, native, row["split"])
        partial_flags.append(row["partials"]["segm_output_ptr"]["bytes_exact"])
    passed = all(
        r["verdict"]["no_zero_time_pass"]
        for c in record["contexts"]
        for r in c["rounds"]
    )
    assert record["no_zero_time_pass"] is passed
    assert record["segments_ge1_ISA_byte_identical_proven"] is False
    assert (root / "NO_ZERO_TIME_OK").is_file() is passed
    assert not (root / "PAIRED_COMPLETE").exists()
    receipt = dict(
        brief=BRIEF,
        completed=True,
        no_zero_time_pass=passed,
        native_ISA_policy_satisfied=False,
        paired_request_allowed=False,
        nomination_allowed=False,
        comparisons=52,
        PV_partial_bytes_exact_all=all(partial_flags),
        raw_samples_retained=True,
        time_screen_sha256=sha(root / "time_screen.json"),
    )
    with (root / "time_review.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


def main():
    import torch
    import triton
    from unittest.mock import patch
    from ow_bench import attention_zero_v_prefetch_unit as unit
    from ow_bench.attention_v_device_owner import DeviceVOwner
    from ow_bench.attention_v_device_revocation_unit import TorchRuntime
    from ow_bench.check_attention_v_device_revocation_result import (
        check_native,
        dynamic_flag,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert triton.__version__ == "3.9.0" and torch.cuda.device_count() == 1
    assert os.environ["TWIN_BUSY"] == "0"
    assert (args.out / "UNIT_OK").is_file()
    root = Path.cwd()
    result = dict(
        brief=BRIEF,
        completed=False,
        time_only=True,
        measured_energy=False,
        writer_debit_included=False,
        paired_request_allowed=False,
        nomination_allowed=False,
        contexts=[],
        source_sha256=sha(Path(__file__)),
        explanation="1x favorable prerequisite only; writer debit required in any later pair",
    )
    save(args.out / "time_screen.json", result)
    for spec in (unit.fixtures.PRIMARY, unit.fixtures.SECONDARY):
        for fmt in ("bf16", "fp8-shift4"):
            f = unit.fixtures.make_fixture(spec, 0, fmt)
            f["call"]["q"].zero_()
            f["call"]["k"].zero_()
            f["call"]["sinks"].zero_()
            f["q_storage_before"] = f["q_pool"].clone()
            unit.certificate_storage(f)
            unit.publish(f, "valid")
            owner = DeviceVOwner(TorchRuntime(f))
            owner.arm_private_fixture()
            # Q=K=sink=0 => S=M=0, P=exp2(0)=1 on every active token.
            # Both contexts are exact page multiples; there is no zero-P page.
            assert spec.context % 64 == 0 and spec.split in (2, 8)
            with owner.trusted_submission():
                stock = unit.launch(f, False)
                candidate = unit.launch(f, True)
            key = "time_" + spec.name + "_" + fmt
            unit.write_check(f, key, candidate, stock)
            later_exact = {}
            for name in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"):
                a = candidate[name][: spec.live, :, 1:].contiguous().view(torch.uint8)
                b = stock[name][: spec.live, :, 1:].contiguous().view(torch.uint8)
                later_exact[name] = torch.equal(a, b)
                assert later_exact[name], (key, name, "later segment bytes")
            for role, row in (
                ("stock-producer", stock["native"]),
                ("stock-reduce", stock["reduce_native"]),
                ("candidate", candidate["native"]),
            ):
                check_native(args.out, row, spec.split)
            dynamic_flag(args.out, candidate["native"])
            comparison = native_comparison(
                root,
                args.out / "native",
                {
                    "stock-producer": stock["native"],
                    "candidate": candidate["native"],
                },
            )
            graphs = {}
            retained = {}
            for enabled in (False, True):
                with patch.object(
                    unit, "native_record", return_value=None
                ), owner.trusted_submission():
                    for _ in range(3):
                        unit.launch(f, enabled, snapshot=False)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with patch.object(
                    unit, "native_record", return_value=None
                ), owner.trusted_submission(capture=True), torch.cuda.graph(graph):
                    for _ in range(8):
                        retained[enabled] = unit.launch(f, enabled, snapshot=False)
                graphs[enabled] = graph

            def replay(graph, count, submission_owner):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                with submission_owner.trusted_submission():
                    start.record()
                    for _ in range(count):
                        graph.replay()
                    end.record()
                end.synchronize()
                return start.elapsed_time(end) * 1000 / (count * 8)

            probe = max(replay(graph, 8, owner) for graph in graphs.values())
            inner = max(1, math.ceil(100000 / (probe * 8)))
            context = dict(
                key=key,
                slots=spec.slots,
                live=spec.live,
                context=spec.context,
                split=spec.split,
                format=fmt,
                Q_K_sink_zero=True,
                zero_P_pages=0,
                owner_live=True,
                writer_debit_included=False,
                native_comparison=comparison,
                later_partial_bytes_exact=later_exact,
                eager_output_bytes_exact=torch.equal(
                    candidate["output"].view(torch.uint8),
                    stock["output"].view(torch.uint8),
                ),
                rounds=[],
            )
            result["contexts"].append(context)
            for round_id in range(2):
                phases = []
                for role in (
                    "stock-before",
                    "stock-null",
                    "stock-after",
                    "stock-before",
                    "candidate",
                    "stock-after",
                ):
                    enabled = role == "candidate"
                    for _ in range(5):
                        graphs[enabled].replay()
                    samples = [replay(graphs[enabled], inner, owner) for _ in range(6)]
                    unit.fixtures.guards(f)
                    unit.certificate_guards(f)
                    assert (
                        owner.state == "armed"
                        and int(f["ownership_enable"].item()) == 1
                    )
                    snapshot = {
                        name: (
                            value.clone() if isinstance(value, torch.Tensor) else value
                        )
                        for name, value in retained[enabled].items()
                    }
                    snapshot.update(
                        output=f["call"]["out"].clone(),
                        native=candidate["native"] if enabled else stock["native"],
                        reduce_native=stock["reduce_native"],
                    )
                    check_key = key + "_r" + str(round_id) + "_p" + str(len(phases))
                    unit.write_check(f, check_key, snapshot, stock)
                    for name in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"):
                        assert torch.equal(
                            snapshot[name][: spec.live, :, 1:]
                            .contiguous()
                            .view(torch.uint8),
                            stock[name][: spec.live, :, 1:]
                            .contiguous()
                            .view(torch.uint8),
                        ), (check_key, name)
                    phases.append(
                        dict(
                            role=role,
                            us=samples,
                            inner=inner,
                            calls_per_graph=8,
                            output_bytes_exact=torch.equal(
                                snapshot["output"].view(torch.uint8),
                                stock["output"].view(torch.uint8),
                            ),
                            later_partial_bytes_exact=True,
                        )
                    )
                context["rounds"].append(
                    dict(round=round_id, phases=phases, verdict=classify(phases))
                )
                save(args.out / "time_screen.json", result)
            del f, stock, candidate, graphs, retained, owner, graph
            gc.collect()
            torch.cuda.empty_cache()
    result["completed"] = True
    result["no_zero_time_pass"] = all(
        r["verdict"]["no_zero_time_pass"]
        for c in result["contexts"]
        for r in c["rounds"]
    )
    result["segments_ge1_ISA_byte_identical_proven"] = all(
        c["native_comparison"]["segments_ge1_ISA_byte_identical_proven"]
        for c in result["contexts"]
    )
    save(args.out / "time_screen.json", result)
    if result["no_zero_time_pass"]:
        (args.out / "NO_ZERO_TIME_OK").write_text(
            "1x no-zero overhead <=3%; not a paired gate\n"
        )
    # Deliberately no PAIRED_COMPLETE or paired authorization marker.


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--review":
        review(Path(sys.argv[2]))
    else:
        main()
