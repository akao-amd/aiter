"""BRIEF.md v1 + Amendment1: SWA graph-table numerical preflight for serving."""

import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess

import torch

from ow_bench import attention_swa_length as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert os.environ.get("AITER_UA_SWA_LENGTH_NARROW") == "1"
    assert ua._UA_SWA_LENGTH_NARROW and ua.DEVICE_ARCH == "gfx1250"
    source = Path(__file__).resolve()
    report = dict(
        brief="v1",
        amendment=1,
        completed=False,
        script_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256(Path(bench.__file__).read_bytes()).hexdigest(),
        aiter_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=source.parents[1]
        ).strip(),
        import_flag_enabled=True,
        nomination_allowed=False,
        fixture_contract="unit-qkv-descales-mathematical-sinks-output-saturation",
        table_rows=192,
        rows=[],
        numerical_bounds_changed=False,
        timings_requested=False,
    )

    def save():
        args.json.write_text(json.dumps(report, indent=2) + "\n")

    save()
    with torch.no_grad():
        for slots, live, capacity, served_length in (
            (168, 168, 131136, 32768),
            (48, 44, 132160, 131072),
        ):
            for edges in (False, True):
                for fp8out, shift in bench.FORMATS:
                    for input_std in bench.INPUT_STDS:
                        identity = dict(
                            slots=slots,
                            live=14 if edges else live,
                            maximum=2049 if edges else capacity,
                            served_length=None if edges else served_length,
                            edges=edges,
                            strided=edges,
                            fp8out=fp8out,
                            shift=shift,
                            input_std=input_std,
                            length_dtype="torch.int64",
                            sinks=True,
                            table_rows=192,
                        )
                        report["active_case"] = identity
                        save()
                        fixture = bench.make_fixture(
                            slots,
                            identity["live"],
                            identity["maximum"],
                            edges=edges,
                            strided=edges,
                            fp8out=fp8out,
                            shift=shift,
                            input_std=input_std,
                            length_dtype=torch.int64,
                            sinks=True,
                            table_rows=192,
                        )
                        if not edges:
                            bench.publish_lengths(fixture, [served_length] * live)
                        # The real import flag must select the public wrapper before
                        # validation steers the stock and candidate comparison arms.
                        ua.unified_attention(**fixture["call"])
                        torch.cuda.synchronize()
                        row = bench.validate(ua, fixture, "narrow")
                        assert row["status"] == "pass" and row["restored_exact"]
                        assert row["initial_capture_exact"]
                        assert row["eager"]["relative_rms"] == 0
                        assert row["fp32_reference_repo_tolerance"]
                        assert len(row["content_replays"]) == 3
                        assert len(row["length_replays"]) == 2
                        for arm in ("stock", "narrow"):
                            for launch in row["audits"][arm]:
                                assert launch["narrow"] is (arm == "narrow")
                                assert launch["grid"] == [4, slots]
                                assert launch["length_dtype"] == "torch.int64"
                        report["rows"].append(
                            {
                                **identity,
                                **row,
                                "physical_table_shape": list(
                                    fixture["call"]["block_table"].shape
                                ),
                                "query_shape": list(fixture["call"]["q"].shape),
                                "length_shape": list(
                                    fixture["call"]["seqused_k"].shape
                                ),
                            }
                        )
                        report.pop("active_case")
                        save()
                        del fixture, row
                        gc.collect()
                        torch.cuda.empty_cache()
    assert len(report["rows"]) == 40
    report["completed"] = True
    save()


if __name__ == "__main__":
    main()
