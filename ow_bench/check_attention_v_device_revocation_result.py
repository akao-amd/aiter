"""BRIEF v1 + Amendment1: strict private device-revocation unit result reader."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET


BRIEF = "v1 + Amendment1"
SOURCE_FILES = (
    "ow_bench/attention_v_device_owner.py",
    "ow_bench/check_attention_v_device_owner.py",
    "ow_bench/attention_v_device_revocation_unit.py",
    "ow_bench/check_attention_v_device_revocation_result.py",
    "op_tests/triton_tests/attention/test_attention_v_device_revocation_unit.py",
    "ow_bench/attention_zero_v_prefetch_kernel.py",
    "ow_bench/attention_zero_v_prefetch_unit.py",
    "ow_bench/check_attention_zero_v_prefetch_artifacts.py",
    "ow_bench/attention_zero_v_prefetch_fixture.py",
    "op_tests/triton_tests/attention/test_attention_zero_v_prefetch_unit.py",
    "ow_bench/attention_decode_sweep.py",
    "aiter/ops/triton/attention/unified_attention.py",
    "aiter/ops/triton/_triton_kernels/attention/unified_attention.py",
    "aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_reduce.py",
    "aiter/ops/triton/configs/gfx1250/triton/attention/unified_attention/DEFAULT.json",
    "aiter/ops/triton/utils/unified_attention_utils.py",
    "aiter/ops/triton/utils/types.py",
)
OWNER_PHASES = (
    "disabled_finite",
    "armed_finite",
    "armed_graph",
    "revoked_stale_nan",
    "restored_revoked",
)


def ordinary_keys():
    names = {
        f"{name}_{fmt}_{phase}"
        for name in (
            "edge-strided",
            "small-cancel",
            "no-sinks",
            "primary",
            "secondary",
            "one-page",
            "three-pages",
            "segment-two-pages",
            "segment-five-pages",
        )
        for fmt in ("bf16", "fp8-shift4")
        for phase in (
            "eager",
            "original_valid",
            "changed_unknown",
            "restored_high_valid",
            "one_head_unknown",
        )
    }
    names |= {
        f"nonfinite_{field}_{tail}" for field in ("k", "v") for tail in ("full", "tail")
    }
    names |= {
        f"transitions_{pattern}_{fmt}_{policy}"
        for pattern in ("alternating", "zero-runs")
        for fmt in ("bf16", "fp8-shift4")
        for policy in ("valid", "unknown")
    }
    return names


def owner_keys():
    return {
        f"owner_{name}_{fmt}_{poison}"
        for name in ("bounded", "edge-strided", "primary", "secondary")
        for fmt in ("bf16", "fp8-shift4")
        for poison in ("full", "tail")
    }


def native_ids():
    names = {
        f"test_gpu_zero_v_prefetch_finite_and_certificate_replay[{fmt}-{name}]"
        for fmt in ("bf16", "fp8-shift4")
        for name in (
            "edge-strided",
            "small-cancel",
            "no-sinks",
            "primary",
            "secondary",
            "one-page",
            "three-pages",
            "segment-two-pages",
            "segment-five-pages",
        )
    }
    names |= {
        f"test_gpu_zero_v_prefetch_nonfinite_fallback[{tail}-{field}]"
        for tail in (False, True)
        for field in ("k", "v")
    }
    names |= {
        f"test_gpu_zero_v_prefetch_transport_transitions[{fmt}-{pattern}]"
        for fmt in ("bf16", "fp8-shift4")
        for pattern in ("alternating", "zero-runs")
    }
    names |= {
        f"test_gpu_captured_attention_permanent_device_revoke[{poison}-{fmt}-{name}]"
        for poison in ("full", "tail")
        for fmt in ("bf16", "fp8-shift4")
        for name in ("bounded", "edge-strided", "primary", "secondary")
    }
    assert len(names) == 42
    return names


def check_xml(path, expected, identities):
    cases = ET.parse(path).findall(".//testcase")
    assert len(cases) == expected, (path, len(cases), expected)
    assert not any(
        c.find(tag) is not None
        for c in cases
        for tag in ("failure", "error", "skipped")
    ), path
    assert {case.attrib["name"] for case in cases} == identities, path


def check_native(root, native, split):
    assert native["private"] == 0
    if native["role"] != "stock-reduce":
        assert "NUM_SEGMENTS_PER_SEQ_" + str(split) + "_" in native["name"]
    if native["role"] == "candidate":
        assert native["warps"] == 1 and native["stages"] == 3
    suffixes = {
        name.rsplit(".", 1)[1]: digest for name, digest in native["artifacts"].items()
    }
    assert set(suffixes) in (
        {"ttgir", "llir", "amdgcn"},
        {"ttir", "ttgir", "llir", "amdgcn"},
    )
    assert native["assembly_sha256"] == suffixes["amdgcn"]
    assert (
        native["bundle_sha256"]
        == hashlib.sha256(
            json.dumps(suffixes, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    for name, digest in native["artifacts"].items():
        assert Path(name).name == name
        assert (
            name
            == native["role"]
            + "_"
            + native["bundle_sha256"]
            + "."
            + name.rsplit(".", 1)[1]
        )
        assert (
            hashlib.sha256((root / "native" / name).read_bytes()).hexdigest() == digest
        )
    assembly = (
        root / "native" / next(n for n in native["artifacts"] if n.endswith(".amdgcn"))
    ).read_text()
    assert re.search(
        r"^\s*\.globl\s+" + re.escape(native["name"]) + r"(?=\s|;|$)", assembly, re.M
    )
    assert int(re.search(r"\.vgpr_count:\s+(\d+)", assembly)[1]) == native["vgpr"]
    assert (
        int(re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", assembly)[1]) == 0
    )


def dynamic_flag(root, native):
    assert native["role"] == "candidate"
    for suffix in ("ttir", "ttgir"):
        paths = [name for name in native["artifacts"] if name.endswith("." + suffix)]
        assert len(paths) == 1, "Owner test requires the actual flag IR"
        text = (root / "native" / paths[0]).read_text()
        assert "%v_ownership_enable_ptr: !tt.ptr<i32>" in text
        loads = list(
            re.finditer(r"^.*\btt.load %v_ownership_enable_ptr\b[^\n]*$", text, re.M)
        )
        assert len(loads) == 1, "Exactly one load from the actual owner pointer"
        line = loads[0].group()
        # Triton 3.9 prints cache policy as an attribute rather than a keyword.
        policies = re.findall(
            r"cacheModifier = cg\b|cachePolicy = #tt.cache_policy<"
            r"cache_modifier = cg, eviction_policy = evict_normal>",
            line,
        )
        assert len(policies) == 1, "Owner load must retain .cg cache policy"
        assert len(re.findall(r"\bisVolatile = true\b", line)) == 1
        assert loads[0].start() + line.index("tt.load") < text.index("scf.for")
    llir = next(name for name in native["artifacts"] if name.endswith(".llir"))
    assert (
        len(
            re.findall(
                r"load volatile (?:<1 x )?i32", (root / "native" / llir).read_text()
            )
        )
        == 1
    )


def check_numerics(row, key):
    assert row["brief"] == BRIEF and row["key"] == key
    assert row["nomination_allowed"] is False and row["empty_bytes_exact"] is True
    nonfinite = key.startswith("nonfinite_") or key.endswith("_revoked_stale_nan")
    assert row["nonfinite_contract_witness"] is nonfinite
    assert (row["slots"], row["split"]) == (
        (48, 8) if key.startswith(("secondary_", "owner_secondary_")) else (168, 2)
    )
    assert set(row["partials"]) == {
        "segm_output_ptr",
        "segm_max_ptr",
        "segm_expsum_ptr",
    }
    for name, detail in row["partials"].items():
        assert detail["nan_mask_equal"] is True and detail["inf_mask_equal"] is True
        if name != "segm_output_ptr":
            assert detail["bytes_exact"] is True
    if nonfinite:
        assert type(row["stock_nan"]) is int and row["stock_nan"] > 0
        assert type(row["candidate_nan"]) is int
        assert row["candidate_nan"] == row["stock_nan"]
    else:
        assert math.isfinite(row["relative_rms"]) and 0 <= row["relative_rms"] <= 0.002
        assert math.isfinite(row["max_abs"]) and row["max_abs"] >= 0
    assert [n["role"] for n in row["native"]] == [
        "stock-producer",
        "stock-reduce",
        "candidate",
    ]
    return nonfinite


def check_owner(row, key):
    assert row["brief"] == BRIEF and row["key"] == key and row["completed"] is True
    for field in (
        "captured_while_enabled",
        "capture_export_rejected",
        "prior_reader_done_after_export",
        "captured_device_flag_disabled",
        "stale_valid_word_after_nan",
        "permanent_revoke",
        "alias_same_backing",
        "benchmark_only",
    ):
        assert row[field] is True, field
    assert type(row["prior_reader_done_before_export"]) is bool
    assert row["captured_graph_recaptures"] == 0 and row["recorded_phases"] == 5
    assert (
        row["production_ownership_migration"] is False
        and row["production_startup_gate"] is False
    )
    assert row["nomination_allowed"] is False
    assert row["format"] in ("bf16", "fp8-shift4") and row["poison"] in ("full", "tail")
    assert key.endswith("_" + row["format"] + "_" + row["poison"])
    assert row["current_length"] > 0
    assert row["poison"] != "tail" or row["current_length"] % 64 != 0
    assert (row["slots"], row["split"]) == (
        (48, 8) if key.startswith("owner_secondary_") else (168, 2)
    )
    assert row["ownership_log"] == [
        ["write", 0],
        ["synchronized"],
        ["private-publication-verified"],
        ["synchronized"],
        ["write", 1],
        ["synchronized"],
        ["write", 0],
        ["synchronized"],
        ["alias-returned"],
        ["alias-returned"],
    ]


def read(root, aiter_pin, sglang_pin, runner):
    identity = json.loads((root / "runtime_identity.json").read_text())
    assert identity["brief"] == BRIEF
    assert identity["aiter_head"] == aiter_pin and identity["sglang_head"] == sglang_pin
    assert identity["arch"] == "gfx1250" and identity["triton_version"] == "3.9.0"
    assert (
        identity["diagnostic_only"] is True and identity["nomination_allowed"] is False
    )
    assert set(identity["source_hashes"]) == set(SOURCE_FILES)
    assert identity["runner_sha256"] == hashlib.sha256(runner.read_bytes()).hexdigest()
    for name, digest in identity["source_hashes"].items():
        assert Path(name).is_absolute() is False and ".." not in Path(name).parts
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        == aiter_pin
    )
    for name, count in (("owner_cpu.json", 12), ("artifact_bookkeeping_cpu.json", 7)):
        cpu = json.loads((root / name).read_text())
        assert cpu["brief"] == BRIEF and cpu["completed"] is True
        assert cpu["tests"] == count and cpu["failures"] == cpu["errors"] == 0
    assert (
        json.loads((root / "owner_cpu.json").read_text())["owner_sha256"]
        == identity["source_hashes"]["ow_bench/attention_v_device_owner.py"]
    )
    assert (
        json.loads((root / "artifact_bookkeeping_cpu.json").read_text())[
            "source_sha256"
        ]
        == identity["source_hashes"]["ow_bench/attention_zero_v_prefetch_unit.py"]
    )
    check_xml(
        root / "first_test.xml",
        1,
        {"test_gpu_captured_attention_permanent_device_revoke[full-bf16-bounded]"},
    )
    check_xml(root / "pytest.xml", 42, native_ids())
    first_owner = {"owner_bounded_bf16_full"}
    owners = owner_keys()
    sets = (
        (
            "first",
            {k + "_" + p for k in first_owner for p in OWNER_PHASES},
            first_owner,
        ),
        (
            "full",
            ordinary_keys() | {k + "_" + p for k in owners for p in OWNER_PHASES},
            owners,
        ),
    )
    records = []
    unique = {}
    for phase, keys, owner_names in sets:
        paths = sorted((root / phase).glob("*.json"))
        assert {p.stem for p in paths} == keys, (phase, len(paths), len(keys))
        for path in paths:
            row = json.loads(path.read_text())
            nonfinite = check_numerics(row, path.stem)
            for native in row["native"]:
                check_native(root, native, row["split"])
                unique[native["role"] + ":" + native["bundle_sha256"]] = native
            if path.stem.startswith("owner_"):
                dynamic_flag(root, row["native"][2])
            records.append(
                dict(
                    stage=phase,
                    key=path.stem,
                    nonfinite=nonfinite,
                    relative_rms=row.get("relative_rms"),
                    max_abs=row.get("max_abs"),
                )
            )
        owner_paths = sorted((root / (phase + "_ownership")).glob("*.json"))
        assert {p.stem for p in owner_paths} == owner_names
        for path in owner_paths:
            row = json.loads(path.read_text())
            check_owner(row, path.stem)
            assert (
                row["producer_source_sha256"]
                == identity["source_hashes"][
                    "ow_bench/attention_zero_v_prefetch_kernel.py"
                ]
            )
    assert len(records) == 187
    flagged = []
    for native in unique.values():
        if native["role"] != "candidate":
            continue
        for name in native["artifacts"]:
            if (
                name.endswith(".ttir")
                and "%v_ownership_enable_ptr: !tt.ptr<i32>"
                in (root / "native" / name).read_text()
            ):
                dynamic_flag(root, native)
                flagged.append(native)
                break
    assert flagged, "No returned dynamic flag load in actual attention producer"
    return dict(
        brief=BRIEF,
        completed=True,
        diagnostic_only=True,
        nomination_allowed=False,
        production_certificate_exists=False,
        production_ownership_migration=False,
        production_startup_gate=False,
        bounded_tests=1,
        full_tests=42,
        CPU_tests=19,
        diagnostic_records=len(records),
        ownership_witnesses=17,
        flagged_native_bundles=len(flagged),
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--aiter-pin", required=True)
    parser.add_argument("--sglang-pin", required=True)
    args = parser.parse_args()
    result = read(
        args.out,
        args.aiter_pin,
        args.sglang_pin,
        Path(os.environ["CODEXA_REQ47_RUNNER"]),
    )
    with (args.out / "unit_result.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    with (args.out / "UNIT_OK").open("x") as stream:
        stream.write(
            "BRIEF v1 + Amendment1: private device-revocation UNIT passed; no production lifetime or energy nomination.\n"
        )


if __name__ == "__main__":
    main()
