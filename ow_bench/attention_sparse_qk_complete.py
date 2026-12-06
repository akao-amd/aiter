"""BRIEF v1 + Amendment1: reject incomplete or unpinned unit collections."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


SOURCES = (
    "attention_sparse_qk_unit.py",
    "attention_sparse_qk_fragments.py",
    "attention_sparse_qk_model.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_rows(bounded):
    rows = [("zero", 13, 49, None), ("basis", 13, 49, None)]
    if not bounded:
        rows += [
            ("basis", row, index, None) for row in range(16) for index in range(64)
        ]
        rows += [("coded", 13, 49, pair) for pair in range(6)]
        rows += [("content_replay", None, None, pair) for pair in (0, 3, 1)]
    return rows


def validate_collection(path, pin, root, bounded):
    result = json.loads(path.read_text())
    assert result["aiter_head"] == pin
    assert result["triton"].startswith("3.9.")
    assert result["arch"].split(":")[0] == "gfx1250"
    for field in (
        "completed",
        "exact_finite_unit_pass",
        "diagnostic_only",
        "native_metadata_proven_for_tested_patterns",
    ):
        assert result[field] is True, field
    for field in ("nomination_allowed", "full_attention_proven", "energy_claim"):
        assert result[field] is False, field
    assert "failure_witness" not in result
    assert result["source_sha256"] == {
        name: digest(root / "ow_bench" / name) for name in SOURCES
    }
    rows = result["rows"]
    assert result["row_count"] == len(rows) == (2 if bounded else 1035)
    actual = [
        (row["case"], row.get("row"), row.get("index"), row.get("pair_offset"))
        for row in rows
    ]
    assert actual == expected_rows(bounded)
    for row in rows:
        assert set(row["metrics"]) == {"dense", "typed", "sparse"}
        for metrics in row["metrics"].values():
            assert type(metrics["mismatches"]) is int and metrics["mismatches"] == 0
            assert math.isfinite(metrics["max_abs"]) and metrics["max_abs"] == 0
    records = result["compiler_records"]
    assert [r["name"] for r in records] == ["dense", "typed", "sparse"]
    native = path.parent / (path.stem + "_native")
    for record in records:
        name = record["name"]
        opcode = (
            "v_swmmac_f32_16x16x128_fp8_fp8"
            if name == "sparse"
            else "v_wmma_f32_16x16x128_fp8_fp8"
        )
        assert record["opcode"] == opcode and record["num_warps"] == 1
        assert record["private_bytes"] == [0]
        assert record["vgpr"] and all(
            type(n) is int and 0 < n <= 256 for n in record["vgpr"]
        )
        assert type(record["lds_bytes"]) is int and 0 <= record["lds_bytes"] <= 4096
        assert set(record["artifacts"]) == {
            name + "." + suffix for suffix in ("amdgcn", "llir", "ttgir")
        }
        for file, sha in record["artifacts"].items():
            assert digest(native / file) == sha
        asm = (native / (name + ".amdgcn")).read_text()
        sites = re.findall(r"^\s*" + opcode + r"\s+.*$", asm, re.M)
        assert len(sites) == 1 and sites[0].strip() == record["site"]
        assert digest(native / (name + ".amdgcn")) == record["assembly_sha256"]
        assert re.findall(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", asm) == ["0"]
        assert re.findall(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm) == [
            str(n) for n in record["vgpr"]
        ]
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    cpu = json.loads((args.out / "cpu_review.json").read_text())
    assert cpu["cpu_audit"] == cpu["cpu_transport"] == "pass"
    assert cpu["gpu_executed"] is False and cpu["nomination_allowed"] is False
    assert (
        cpu["packed_words_checked"] == 11200 and cpu["integer_product_entries"] == 1792
    )
    count = validate_collection(args.out / "bounded.json", args.pin, args.root, True)
    count += validate_collection(args.out / "full.json", args.pin, args.root, False)
    result = {
        "brief": "v1 + Amendment1",
        "unit_collection": "pass",
        "unit_rows": count,
        "aiter_pin": args.pin,
        "diagnostic_only": True,
        "nomination_allowed": False,
        "gate_scope": "finite integer primitive only",
    }
    (args.out / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
