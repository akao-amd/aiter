"""BRIEF v1 + Amendment1: strict finite sparse-PV unit collection reader.

Reject incomplete inventories, numerical deviations and unpinned artifacts.
Finite unit qualification never permits an energy or serving nomination.
"""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re


SOURCES = (
    "attention_sparse_pv_unit.py",
    "attention_sparse_pv_fragments.py",
    "attention_sparse_pv_model.py",
)
ARMS = ("dense", "scalar", "bundled")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(bounded):
    # Independent of the launcher's model import and manifest generator.
    result = []
    for stride in (256, 512):
        for case in ("zero", "basis"):
            result.append(dict(case=case, row=13, token=49, seed=0, stride=stride))
    if bounded:
        return result
    for row in range(16):
        for token in range(64):
            result.append(dict(case="basis", row=row, token=token, seed=0, stride=256))
    for stride in (128, 256, 512):
        for seed in range(6):
            result.append(
                dict(case="coded", row=13, token=49, seed=seed, stride=stride)
            )
    for stride in (128, 256, 512):
        for seed in (0, 3, 1):
            result.append(
                dict(case="content_replay", row=13, token=49, seed=seed, stride=stride)
            )
    return result


def raw_waits(assembly, arm):
    # Independently recover the emitted raw instruction sequence.
    stream = []
    for line in assembly.splitlines():
        line = line.strip()
        if re.match(r"(?:v_|s_|ds_|global_|flat_)", line):
            stream.append(line)
    indices = [
        i
        for i, line in enumerate(stream)
        if line.startswith("v_swmmac_f32_16x16x128_fp8_fp8 ")
    ]
    assert len(indices) == 4
    if arm == "scalar":
        assert all(stream[i + 1] == "s_wait_alu depctr_va_vdst(0)" for i in indices)
    else:
        assert indices == [indices[0] + i for i in range(4)]
        assert stream[indices[3] + 1] == "s_wait_alu depctr_va_vdst(0)"
        for tile, index in enumerate(indices):
            assert (
                stream[index]
                == f"v_swmmac_f32_16x16x128_fp8_fp8 v[{tile * 8}:{tile * 8 + 7}], v[32:39], v[{40 + tile * 16}:{55 + tile * 16}], v[104:105]"
            )


def validate_collection(path, pin, root, bounded):
    data = json.loads(path.read_text())
    assert data["brief"] == "v1 + Amendment1" and data["kind"] == "sparse_pv_unit"
    assert data["aiter_head"] == pin
    assert data["arch"].split(":")[0] == "gfx1250" and data["triton"].startswith("3.9.")
    assert data["twin_busy"] == 0 and data["bounded"] is bounded
    for field in ("completed", "exact_finite_unit_pass", "diagnostic_only"):
        assert data[field] is True, field
    for field in (
        "nomination_allowed",
        "full_attention_proven",
        "general_fp8_accumulation_proven",
        "energy_claim",
    ):
        assert data[field] is False, field
    assert data["gate_scope"] == "finite integer PV fragment only"
    assert "failure_witness" not in data
    assert data["source_sha256"] == {
        name: digest(root / "ow_bench" / name) for name in SOURCES
    }
    rows = data["rows"]
    expected = inventory(bounded)
    assert len(rows) == data["row_count"] == len(expected) == (4 if bounded else 1055)
    for actual, spec in zip(rows, expected):
        assert {key: actual[key] for key in spec} == spec
        assert actual["canaries_and_input_immutability_pass"] is True
        assert set(actual["metrics"]) == set(ARMS)
        for metrics in actual["metrics"].values():
            assert type(metrics["mismatches"]) is int and metrics["mismatches"] == 0
            assert math.isfinite(metrics["max_abs"]) and metrics["max_abs"] == 0
    strides = {256, 512} if bounded else {128, 256, 512}
    assert set(data["compiler_records"]) == {str(stride) for stride in strides}
    for stride in strides:
        records = data["compiler_records"][str(stride)]
        assert [record["name"] for record in records] == list(ARMS)
        native = path.parent / (path.stem + "_native_s" + str(stride))
        for record in records:
            arm = record["name"]
            opcode = (
                "v_wmma_f32_16x16x64_fp8_fp8"
                if arm == "dense"
                else "v_swmmac_f32_16x16x128_fp8_fp8"
            )
            assert record["opcode"] == opcode and record["num_warps"] == 1
            assert record["private_bytes"] == 0
            assert type(record["lds_bytes"]) is int and 0 <= record["lds_bytes"] <= 4096
            assert record["vgpr"] and all(
                type(value) is int and 0 < value <= 512 for value in record["vgpr"]
            )
            assert set(record["artifacts"]) == {
                arm + "." + suffix for suffix in ("ttgir", "llir", "amdgcn")
            }
            for name, sha in record["artifacts"].items():
                assert digest(native / name) == sha
            assembly = (native / (arm + ".amdgcn")).read_text()
            sites = re.findall(r"^\s*" + opcode + r"\s+.*$", assembly, re.M)
            assert len(sites) == (8 if arm == "dense" else 4)
            assert [site.strip() for site in sites] == record["sites"]
            assert re.findall(
                r"\.amdhsa_private_segment_fixed_size\s+(\d+)", assembly
            ) == ["0"]
            assert re.findall(r"\.amdhsa_next_free_vgpr\s+(\d+)", assembly) == [
                str(value) for value in record["vgpr"]
            ]
            if arm != "dense":
                raw_waits(assembly, arm)
    return len(rows)


def validate_cpu(path, root):
    cpu = json.loads(path.read_text())
    spec = importlib.util.spec_from_file_location(
        "strict_pv_model", root / "ow_bench" / "attention_sparse_pv_model.py"
    )
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    for key, value in model.coordinates().items():
        assert cpu[key] == value
    assert (
        cpu["cpu_fixture_audit"] == "pass"
        and cpu["independent_integer_outputs"] == 18432
    )
    assert (
        cpu["bounded_inventory"] == inventory(True)
        and cpu["full_inventory_rows"] == 1055
    )
    assert (
        cpu["gpu_executed"] is False
        and cpu["nomination_allowed"] is False
        and cpu["energy_claim"] is False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    validate_cpu(args.out / "cpu_review.json", args.root)
    count = validate_collection(args.out / "bounded.json", args.pin, args.root, True)
    count += validate_collection(args.out / "full.json", args.pin, args.root, False)
    result = dict(
        brief="v1 + Amendment1",
        unit_collection="pass",
        unit_rows=count,
        aiter_pin=args.pin,
        diagnostic_only=True,
        nomination_allowed=False,
        energy_claim=False,
        gate_scope="finite integer PV fragment only",
    )
    (args.out / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
