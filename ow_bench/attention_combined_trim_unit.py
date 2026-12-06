"""BRIEF.md v1 + Amendment1: fail-closed native combined unit receipt.

This validates exact-test inventory and returned actual compiler artifacts.
It does not interpret unit correctness as an energy or serving nomination.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

BASE = "40c2bdd475e5b0b726394e65e3e1bc460606396e"
KERNEL = "ow_bench/attention_combined_trim_kernel.py"
HELPERS = (
    KERNEL,
    "ow_bench/attention_combined_trim_reference_kernel.py",
    "ow_bench/attention_combined_trim.py",
    "ow_bench/attention_page_layout_fixture.py",
    "ow_bench/test_attention_combined_trim.py",
    "ow_bench/attention_combined_trim_unit.py",
    "ow_bench/attention_decode_sweep.py",
)
PRODUCTION = (
    "aiter/ops/triton/attention/unified_attention.py",
    "aiter/ops/triton/_triton_kernels/attention/unified_attention.py",
    "aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_reduce.py",
    "aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_2d.py",
    "aiter/ops/triton/configs/gfx1250/gluon/attention/unified_attention/DEFAULT.json",
    "aiter/ops/triton/configs/gfx1250/triton/attention/unified_attention/DEFAULT.json",
)
FIRST = "test_gpu_exact_served_partials_and_content_replay[edge-strided-bf16-combined]"
GPU = {
    f"test_gpu_exact_served_partials_and_content_replay[{spec}-{fmt}-{selected}]"
    for spec in (
        "tp2-32k",
        "tp2-128k",
        "edge-strided",
        "edge-empty",
        "edge-small-cancel",
    )
    for fmt in ("bf16", "fp8-shift4")
    for selected in ("clone", "combined")
} | {f"test_gpu_odd_tail_exact[{n}-combined]" for n in (63, 64, 65, 127, 129)}
CPU = (
    {
        f"test_cpu_owned_hook_keeps_every_input[{v}]"
        for v in ("stock", "clone", "combined")
    }
    | {
        f"test_cpu_unowned_pointer_alias_rejected[{v}]"
        for v in (
            "query_ptr",
            "key_cache_ptr",
            "value_cache_ptr",
            "block_tables_ptr",
            "seq_lens_ptr",
        )
    }
    | {
        f"test_cpu_partial_reads_exclude_inactive_segments[{n}]"
        for n in (1, 63, 64, 65, 129, 2049)
    }
    | {
        "test_cpu_mode_zero_body_is_b12",
        "test_cpu_mode_one_body_is_qualified_composition",
        "test_cpu_replay_guard_allows_only_declared_query_mutation",
    }
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source(root, pin, name):
    return subprocess.check_output(["git", "show", pin + ":" + name], cwd=root)


def identity(root, pin):
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        == pin
    )
    hashes = {
        name: digest((root / name).read_bytes()) for name in (*HELPERS, *PRODUCTION)
    }
    for name in hashes:
        assert hashes[name] == digest(source(root, pin, name)), name
    for name in PRODUCTION:
        assert source(root, pin, name) == source(root, BASE, name), name
    return dict(brief="v1", amendment=1, aiter_pin=pin, baseline=BASE, hashes=hashes)


def checked_xml(path, expected):
    cases = list(ET.parse(path).iter("testcase"))
    names = [c.attrib["name"] for c in cases]
    assert len(names) == len(set(names)) and set(names) == expected, names
    assert all(
        not any(x.tag in ("failure", "error", "skipped") for x in c) for c in cases
    )


def zero_parity(row):
    assert row["status"] == "pass" and row["empty_bytes_exact"] is True
    for key in ("rms", "relative_rms", "max_abs"):
        assert row[key] == 0.0, (key, row)
    assert row["fixed_rms_limit"] == 0.002
    assert (row["element_atol"], row["element_rtol"]) == (0.015, 0.01)
    assert row["active_rows"] > 0 and row["empty_rows"] >= 0


def review(directory, pin, root):
    marker = json.loads((directory / "identity.json").read_text())
    assert marker["aiter_pin"] == pin and marker["baseline"] == BASE
    assert set(marker["hashes"]) == set((*HELPERS, *PRODUCTION))
    for name, value in marker["hashes"].items():
        assert digest(source(root, pin, name)) == value
    for name in PRODUCTION:
        assert source(root, pin, name) == source(root, BASE, name)
    assert (len(CPU), len(GPU)) == (17, 25)
    records = []
    for phase, wanted, xml in (
        ("first", {FIRST}, "first_test"),
        ("full", GPU, "pytest"),
    ):
        checked_xml(
            directory / (xml + ".xml"), wanted if phase == "first" else CPU | GPU
        )
        rows = [
            json.loads(line)
            for line in (directory / ("validation_" + phase + ".jsonl"))
            .read_text()
            .splitlines()
        ]
        names = [r["test_id"].split("::")[-1] for r in rows]
        assert len(names) == len(set(names)) and set(names) == wanted
        for row in rows:
            assert row["phase"] == phase and row["aiter_pin"] == pin
            assert row["kernel_sha256"] == marker["hashes"][KERNEL]
            assert (
                row["numerical_bounds_changed"] is False
                and row["nomination_allowed"] is False
            )
            for key in (
                "stock_candidate_bytes_exact",
                "active_fp32_partials_exact",
                "graphs_exact",
                "guards_intact",
            ):
                assert row[key] is True
            assert row["status"] == "pass"
            assert len(row["active_partial_elements"]) == 3 and all(
                n > 0 for n in row["active_partial_elements"]
            )
            zero_parity(row["eager"])
            assert (row["reference_atol"], row["reference_rtol"]) == (0.15, 0.15)
            for ref in (row["stock_reference"], row["candidate_reference"]):
                assert ref["status"] == "pass" and ref["mismatched"] == 0
                assert (ref["atol"], ref["rtol"]) == (0.15, 0.15)
                assert ref["elements"] > 0 and all(
                    n == 0 for n in ref["per_sequence_mismatched"]
                )
                assert all(math.isfinite(ref[k]) for k in ("max_abs", "rms"))
            calibrated = row["format"] != "bf16" and not row["spec"]["edges"]
            assert (row["calibration"] is not None) == calibrated
            if calibrated:
                assert set(row["calibration"]) == {"stock", row["selected"]}
                for value in row["calibration"].values():
                    assert (value["rms_limit"], value["quant_ratio_limit"]) == (
                        0.05,
                        1.25,
                    )
                    assert math.isfinite(value["relative_rms"]) and math.isfinite(
                        value["dynamic_quant_rms"]
                    )
                    assert value["relative_rms"] <= min(
                        0.05, 1.25 * value["dynamic_quant_rms"]
                    )
            for replay in row["replays"]:
                zero_parity(replay["stock_candidate"])
                assert replay["fresh_exact"] is True
                if replay["field"] in ("q", "k", "v"):
                    assert (
                        math.isfinite(replay["visibility"])
                        and replay["visibility"] >= 0.02
                    )
                    assert replay["restored_exact"] is True
            fields = {r["field"] for r in row["replays"]}
            assert fields == {"q", "k", "v"} | (
                {"length-grow", "length-shrink", "length-restore"}
                if row["spec"]["edges"]
                else set()
            )
            for record in row["audits"]:
                assert (
                    record["selected"] == row["selected"]
                    or record["selected"] == "stock"
                )
                assert record["slots"] == row["spec"]["slots"]
                assert record["length_type"] == "torch." + row["spec"]["length_type"]
                if record["role"] != "reduce":
                    assert (
                        record["sink_type"]
                        == {
                            "none": None,
                            "bf16": "torch.bfloat16",
                            "fp32": "torch.float32",
                        }[row["spec"]["sink"]]
                    )
                    assert (
                        record["kv_strides"]
                        == [
                            64 * row["spec"]["token_stride"],
                            row["spec"]["token_stride"],
                        ]
                        * 2
                    )
            producer_fma = {
                record["fma_sites"]
                for record in row["audits"]
                if record["role"] != "reduce"
            }
            assert (
                len(producer_fma) == 1
            ), "Stock and candidate contraction sites differ"
            records.extend(row["audits"])
    wanted = {r["assembly_sha256"] for r in records}
    artifacts = {}
    for path in (directory / "numerics_tc").rglob("*.amdgcn"):
        asm = path.read_bytes()
        sha = digest(asm)
        if sha not in wanted:
            continue
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["target"] == dict(backend="hip", arch="gfx1250", warp_size=32)
        assert meta["triton_version"] == "3.9.0" and meta["enable_fp_fusion"] is True
        text = asm.decode()

        def resource(field):
            hits = re.findall(field + r"\s+(\d+)", text)
            assert len(hits) == 1
            return int(hits[0])

        value = dict(
            assembly_sha256=sha,
            shared_bytes=meta["shared"],
            num_warps=meta["num_warps"],
            num_stages=meta["num_stages"],
            fp_fusion_enabled=meta["enable_fp_fusion"],
            private_bytes=resource(r"\.amdhsa_private_segment_fixed_size"),
            vgpr=resource(r"\.vgpr_count:"),
            sgpr=resource(r"\.sgpr_count:"),
            fma_sites=len(re.findall(r"^\s+v_fma(?:c)?_f32", text, re.M)),
            name=meta["name"],
            cache_hash=meta["hash"],
            tensor_load_sites=text.count("tensor_load_to_lds"),
            hashes={
                suffix: digest(path.with_suffix(suffix).read_bytes())
                for suffix in (".json", ".source", ".ttgir", ".llir", ".amdgcn")
            },
        )
        assert value["private_bytes"] == 0
        if sha in artifacts:
            assert value == artifacts[sha]
        artifacts[sha] = value
    assert wanted == set(artifacts), "Missing actual compiler artifact"
    for row in records:
        native = artifacts[row["assembly_sha256"]]
        for key in (
            "shared_bytes",
            "num_warps",
            "num_stages",
            "fp_fusion_enabled",
            "private_bytes",
            "vgpr",
            "sgpr",
            "fma_sites",
            "name",
            "cache_hash",
            "tensor_load_sites",
        ):
            assert row[key] == native[key], key
        assert row["role"] in ("stock", "clone", "combined", "reduce")
        assert row["split"] == (2 if row["slots"] == 168 else 8)
        producer = row["role"] != "reduce"
        assert row["grid"] == (
            [2, row["slots"], row["split"]] if producer else [row["slots"]]
        )
        expected_name = {
            "stock": "kernel_unified_attention_decode_2h",
            "clone": "kernel_unified_attention_combined_trim",
            "combined": "kernel_unified_attention_combined_trim",
            "reduce": "reduce_segments_gluon",
        }[row["role"]]
        assert row["name"].startswith(expected_name)
        if producer:
            assert (row["num_warps"], row["num_stages"]) == (1, 3)
            assert row["output_dtype"] == "torch.float32"
            assert (
                row["combined_mode"]
                == {"stock": None, "clone": 0, "combined": 1}[row["role"]]
            )
    return dict(
        brief="v1",
        amendment=1,
        status="NATIVE_UNIT_QUALIFIED",
        completed=True,
        aiter_pin=pin,
        baseline=BASE,
        total_tests=len(CPU | GPU),
        native_tests=25,
        bounded_tests=1,
        validation_rows=26,
        launch_records=len(records),
        artifacts=list(artifacts.values()),
        identity=marker,
        numerical_bounds_changed=False,
        energy_arms=0,
        nomination_allowed=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--identity", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = (
        identity(root, args.pin) if args.identity else review(args.out, args.pin, root)
    )
    (
        args.out / ("identity.json" if args.identity else "qualification.json")
    ).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("hashes", "artifacts", "identity")
            }
        )
    )


if __name__ == "__main__":
    main()
