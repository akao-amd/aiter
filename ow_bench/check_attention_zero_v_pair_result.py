"""BRIEF v1 + Amendment1: strict owned/writer paired energy receipt.

Gross socket J is counted once. Cap or noise failures are retained as
inconclusive, never as an integration nomination.
"""

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

from ow_bench import attention_zero_v_pair as bench

SOURCE_FILES = tuple(
    sorted(
        set(bench.PRODUCTION)
        | {
            "ow_bench/attention_zero_v_pair.py",
            "ow_bench/attention_zero_v_pair_fixture.py",
            "ow_bench/attention_zero_v_pair_writer.py",
            "ow_bench/attention_zero_v_pair_pattern.py",
            "ow_bench/attention_zero_v_pair_counter.py",
            "ow_bench/data/attention_zero_v_pair_reference.json",
            "ow_bench/check_attention_zero_v_pair_result.py",
            "ow_bench/check_attention_zero_v_pair_cpu.py",
            "ow_bench/attention_zero_v_prefetch_kernel.py",
            "ow_bench/attention_zero_v_prefetch_unit.py",
            "ow_bench/attention_zero_v_prefetch_fixture.py",
            "ow_bench/attention_v_device_owner.py",
            "ow_bench/attention_v_device_revocation_unit.py",
            "ow_bench/check_attention_v_device_revocation_result.py",
            "ow_bench/attention_decode_sweep.py",
            "ow_bench/attention_read_pair.py",
            "ow_bench/hbm_read_pair.py",
            "ow_bench/hbm_read_mix.py",
            "ow_bench/power_sample.py",
            "aiter/ops/triton/utils/unified_attention_utils.py",
            "aiter/ops/triton/utils/types.py",
            "aiter/ops/triton/utils/_triton/kernel_repr.py",
        }
    )
)
SG_FILES = (
    "python/sglang/kernels/ops/attention/fused_qk_rope_reshape_and_cache.py",
    "python/sglang/kernels/ops/attention/_v_certificate_bench/kernels.py",
)


def sglang_build_changes(root, pin):
    """Allow only the controller's exact ROCm packaging substitutions."""
    templates = {
        "python/pyproject.toml": "python/pyproject_other.toml",
        "python/sglang/kernels/aot/pyproject.toml": (
            "python/sglang/kernels/aot/pyproject_rocm.toml"
        ),
    }
    changes = subprocess.check_output(
        ["git", "diff", "--name-only", "-z", "HEAD", "--", "python"], cwd=root
    )
    changed = [name.decode() for name in changes.split(b"\0") if name]
    assert set(changed) <= templates.keys(), changed
    substitutions = {}
    for name in sorted(changed):
        template = templates[name]
        expected = subprocess.check_output(
            ["git", "show", pin + ":" + template], cwd=root
        )
        path = root / name
        assert path.is_file() and not path.is_symlink()
        assert path.read_bytes() == expected, (name, "not the committed build template")
        substitutions[name] = dict(
            template=template, sha256=hashlib.sha256(expected).hexdigest()
        )
    return substitutions


def source_identity(root, sgroot, pin, sgpin, runner, hips):
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        == pin
    )
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=sgroot, text=True
        ).strip()
        == sgpin
    )
    assert not subprocess.check_output(
        ["git", "diff", "--name-only", "HEAD", "--", "aiter", "ow_bench"], cwd=root
    )
    build_changes = sglang_build_changes(sgroot, sgpin)
    assert not subprocess.check_output(
        ["git", "diff", "--name-only", bench.BASE, pin, "--", "aiter"], cwd=root
    )
    assert not subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            "a1deb9eead71624009248f5640fd07f49233d3ca",
            sgpin,
            "--",
            "python/sglang",
            ":!python/sglang/kernels/ops/attention/_v_certificate_bench",
        ],
        cwd=sgroot,
    )
    hashes, sg_hashes = {}, {}
    for directory, head, names, out in (
        (root, pin, SOURCE_FILES, hashes),
        (sgroot, sgpin, SG_FILES, sg_hashes),
    ):
        for name in names:
            raw = (directory / name).read_bytes()
            assert raw == subprocess.check_output(
                ["git", "show", head + ":" + name], cwd=directory
            )
            out[name] = hashlib.sha256(raw).hexdigest()
    assert sgpin == bench.fixture.Writer.__init__.__globals__["SG_PIN"]
    bench.selector(hips)
    return dict(
        brief="v1 + Amendment1",
        aiter_pin=pin,
        sglang_pin=sgpin,
        source_hashes=hashes,
        sglang_source_hashes=sg_hashes,
        sglang_build_generated_changes=build_changes,
        runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest(),
        controller_pair=hips,
        diagnostic_only=True,
        nomination_allowed=False,
        triton=bench.triton.__version__,
    )


def numeric(row):
    assert row["status"] == "pass" and row["empty_bytes_exact"] is True
    assert row["guards_intact"] is True
    assert set(row["partials"]) == set(bench.fixture.PARTIALS)
    for name, detail in row["partials"].items():
        assert detail["nonfinite_masks_exact"] is True
        if name != "segm_output_ptr":
            assert detail["bytes_exact"] is True
    if row["nonfinite"]:
        assert row["relative_rms"] is None and row["max_abs"] is None
    else:
        assert math.isfinite(row["relative_rms"]) and 0 <= row["relative_rms"] <= 0.002
        assert math.isfinite(row["max_abs"]) and row["max_abs"] >= 0


def numerical_row(root, row, spec, bank, group):
    workload, fmt = group.split("/")
    assert row["status"] == "pass" and row["spec"] == asdict(spec)
    assert row["bank"] == bank and row["workload"] == workload and row["format"] == fmt
    assert row["writer_bytes_preserved"] is True and row["owner_live"] is True
    numeric(row["eager"])
    numeric(row["counter_parity"])
    assert row["eager"]["nonfinite"] is row["counter_parity"]["nonfinite"] is False
    assert [r["name"] for r in row["replays"]] == ["stock", "candidate", "k", "v"]
    for r in row["replays"]:
        for name in ("parity",) if "parity" in r else ("changed", "restored"):
            numeric(r[name])
            assert r[name]["nonfinite"] is False
        if r["name"] in ("k", "v"):
            assert (
                math.isfinite(r["visible_relative_rms"])
                and r["visible_relative_rms"] >= 0.02
            )
    oracle = row["stock_reference"]
    assert oracle["status"] == "pass" and oracle["finite"] is True
    assert (
        oracle["atol"] == oracle["rtol"] == 0.15
        and oracle["elements"] == spec.live * 32 * 64
    )
    calibration = oracle["calibration"]
    if fmt == "fp8-shift4":
        assert (
            calibration["rms_limit"] == 0.05
            and calibration["quant_ratio_limit"] == 1.25
        )
        assert (
            math.isfinite(calibration["relative_rms"])
            and 0 <= calibration["relative_rms"] <= 0.05
        )
        assert (
            math.isfinite(calibration["dynamic_quant_rms"])
            and calibration["dynamic_quant_rms"] >= 0
        )
        assert calibration["relative_rms"] <= 1.25 * calibration["dynamic_quant_rms"]
    else:
        assert calibration is None
    c = row["counter"]
    assert c["status"] == "pass" and c["exact_CPU_pattern"] is True
    assert (
        c["diagnostic_only"] is True
        and c["timed"] is False
        and c["guards_intact"] is True
    )
    assert c["fields"] == list(bench.fixture.FIELDS)
    zero = bench.fixture.patterns(bank, workload, spec.live, spec.context // 64)
    assert c["pattern_sha256"] == hashlib.sha256(zero.tobytes()).hexdigest()
    values, expected = bench.fixture.expected_counts(zero)
    assert c["segments"] == expected
    assert c["statistics_sha256"] == hashlib.sha256(values.tobytes()).hexdigest()
    bench.fixture.native_gate(root, row)


def power_samples(raw, physical):
    values = []
    previous = -math.inf
    for r in raw:
        assert r["status"] == "pass"
        a, b = r["start_epoch_s"], r["end_epoch_s"]
        assert math.isfinite(a) and math.isfinite(b) and previous < a <= b
        previous = b
        assert len(r["out"]["gpu_data"]) == 1
        gpu = r["out"]["gpu_data"][0]
        assert gpu["gpu"] == int(physical)
        p = gpu["power"]["socket_power"]
        assert p["unit"] == "W" and math.isfinite(p["value"]) and p["value"] > 0
        clocks = {}
        for name, v in gpu["clock"].items():
            if name.startswith("gfx_") and v["clk"] != "N/A":
                assert (
                    v["clk"]["unit"] == "MHz"
                    and math.isfinite(v["clk"]["value"])
                    and v["clk"]["value"] > 0
                )
                clocks[name] = v["clk"]["value"]
        assert clocks
        values.append(dict(start=a, end=b, watts=p["value"], clocks=clocks))
    assert values
    return values


def window_stats(window, power, minimum):
    start, end = window["start_epoch_s"], window["end_epoch_s"]
    inside = [r for r in power if r["start"] >= start + 0.5 and r["end"] <= end - 0.5]
    assert len(inside) >= minimum
    assert inside[0]["start"] - start <= 2 and end - inside[-1]["end"] <= 2
    assert all(b["start"] - a["end"] <= 2 for a, b in zip(inside, inside[1:]))
    domains = set.intersection(*(set(r["clocks"]) for r in inside))
    assert domains
    median = statistics.median(r["watts"] for r in inside)
    fraction = statistics.fmean(r["watts"] >= 1568 for r in inside)
    return dict(
        samples=len(inside),
        mean_w=statistics.fmean(r["watts"] for r in inside),
        median_w=median,
        cap_fraction=fraction,
        cap_qualified=median >= 1568 and fraction >= 0.8,
        center=(start + end) / 2,
        gfx_median_mhz={
            d: statistics.median(r["clocks"][d] for r in inside)
            for d in sorted(domains)
        },
    )


def energy(result, raw):
    ids = bench.selector(result["hip_visible_devices"])
    assert result["power_streams"] == 1 and result["power_physical_hip"] == ids[0]
    assert result["active_partitions"] == 2 and result["runner_twin_busy"] == 0
    power = power_samples(raw, ids[0])
    assert len(result["idle"]) == 8 and len(result["blocks"]) == bench.PHASE_COUNT
    idle = {}
    for row in result["idle"]:
        assert row["group"] in bench.GROUPS and type(row["after"]) is bool
        key = (row["group"], row["after"])
        assert key not in idle and row["end_epoch_s"] - row["start_epoch_s"] >= 7.9
        idle[key] = dict(**row, **window_stats(row, power, 4))
    assert set(idle) == {(g, a) for g in bench.GROUPS for a in (False, True)}
    phases = []
    previous = -math.inf
    for identity, row in zip(bench.phase_schedule(), result["blocks"], strict=True):
        assert {k: row[k] for k in identity} == identity
        assert len(row["workers"]) == len(row["checks"]) == 2
        geometry = bench.read.pair.pair_geometry(row["workers"])
        assert row["pair"] == geometry
        assert previous < geometry["start_epoch_s"]
        previous = geometry["end_epoch_s"]
        for rank, (w, c) in enumerate(zip(row["workers"], row["checks"], strict=True)):
            assert (
                w["rank"] == c["rank"] == rank
                and w["identity"] == c["identity"] == identity
            )
            assert w["kind"] == "timing" and c["kind"] == "checked"
            assert w["timing"]["median_us"] == statistics.median(
                w["timing"]["samples_us"]
            )
            assert all(
                0.8 <= value / w["timing"]["median_us"] <= 1.2
                for value in w["timing"]["samples_us"]
            )
            assert w["audit"] == dict(
                selected=identity["selected"],
                graph_calls=8,
                banks=4,
                nbytes=bench.NBYTES,
                group=identity["group"],
                writer_calls_per_graph=0 if identity["selected"] == "read" else 8,
                live_owner_flag=identity["selected"] == "candidate",
                diagnostic_counter_timed=False,
            )
            gate = dict(status="pass", exact=True, banks=4, guards_intact=True)
            if identity["selected"] != "read":
                gate.update(finite=True, owner_live=True, writer_debit=True)
            assert c["output_gate"] == gate
        stats = window_stats(geometry, power, 7)
        a, b = idle[(identity["group"], False)], idle[(identity["group"], True)]
        assert (
            a["end_epoch_s"]
            < geometry["start_epoch_s"]
            < geometry["end_epoch_s"]
            < b["start_epoch_s"]
        )
        f = (stats["center"] - a["center"]) / (b["center"] - a["center"])
        assert 0 <= f <= 1
        idle_w = a["mean_w"] + f * (b["mean_w"] - a["mean_w"])
        duration = geometry["end_epoch_s"] - geometry["start_epoch_s"]
        gross = stats["mean_w"] * duration
        above = (stats["mean_w"] - idle_w) * duration
        calls = sum(geometry["completed_calls_by_partition"])
        phases.append(
            dict(
                **identity,
                **stats,
                idle_w=idle_w,
                gross_socket_j=gross,
                above_idle_socket_j=above,
                gross_j_per_logical_partition_call=gross / calls,
                above_idle_j_per_logical_partition_call=above / calls,
                gross_pj_per_stock_requested_KV_byte=gross
                * 1e12
                / geometry["requested_bytes_total"],
                above_idle_pj_per_stock_requested_KV_byte=above
                * 1e12
                / geometry["requested_bytes_total"],
                wall_us_per_paired_call=duration
                * 1e6
                / geometry["completed_calls_by_partition"][0],
                GPU_us=[w["timing"]["median_us"] for w in row["workers"]],
                overlap_fraction=geometry["overlap_fraction"],
                gpu_duty=geometry["gpu_duty_by_partition"],
            )
        )
    triples = []
    for offset in range(0, bench.PHASE_COUNT, 3):
        a, b, c = phases[offset : offset + 3]
        x, y, z = [p["gross_j_per_logical_partition_call"] for p in (a, b, c)]
        baseline = (x + z) / 2
        triples.append(
            dict(
                group=b["group"],
                round=b["round"],
                name=b["name"],
                gross_change_pct=100 * (y / baseline - 1),
                gross_saving_pct=100 * (1 - y / baseline),
                a_drift_pct=100 * abs(z - x) / baseline,
                below_both_stock=y < min(x, z),
                time_change_pct=100
                * (
                    b["wall_us_per_paired_call"]
                    / statistics.fmean(p["wall_us_per_paired_call"] for p in (a, c))
                    - 1
                ),
                above_idle_change_pct=100
                * (
                    b["above_idle_j_per_logical_partition_call"]
                    / statistics.fmean(
                        p["above_idle_j_per_logical_partition_call"] for p in (a, c)
                    )
                    - 1
                ),
            )
        )
    drift = max(t["a_drift_pct"] for t in triples)
    null = max(abs(t["gross_change_pct"]) for t in triples if t["name"] != "omission")
    noise = 2 * max(drift, null)
    qualified = all(p["cap_qualified"] for p in phases) and drift <= 3
    adjacency = [
        t
        for t in triples
        if t["name"] == "omission" and t["group"].startswith("adjacency/")
    ]
    nozero = [
        t
        for t in triples
        if t["name"] == "omission" and t["group"].startswith("no-zero/")
    ]
    won = qualified and all(
        t["below_both_stock"]
        and t["gross_saving_pct"] >= 2
        and t["gross_saving_pct"] > noise
        for t in adjacency
    )
    noharm = all(t["gross_change_pct"] <= noise for t in nozero)
    loss = qualified and any(t["gross_change_pct"] > noise for t in adjacency)
    return dict(
        brief="v1 + Amendment1",
        completed=True,
        diagnostic_only=True,
        nomination_allowed=False,
        phases=phases,
        triplets=triples,
        maximum_global_A_drift_pct=drift,
        maximum_global_null_pct=null,
        twice_global_noise_pct=noise,
        cap_and_drift_qualified=qualified,
        adjacency_meets_2pct_floor=won,
        no_zero_no_qualified_loss=noharm,
        paired_screen_pass=won and noharm,
        verdict=(
            "PRIVATE_PAIRED_WIN"
            if won and noharm
            else (
                "PARK_QUALIFIED_LOSS"
                if loss
                else (
                    "INCONCLUSIVE"
                    if not qualified or not won
                    else "PARK_NO_ZERO_OVERHEAD"
                )
            )
        ),
        production_alias_migration=False,
        startup_reload_cost_measured=False,
        origin="synthetic_QK_patterns_approximating_benchmark_random_id_KV_adjacency",
        metric="one physical socket gross J including writer, producer, reduce and idle once",
    )


def read(root, pin, sgpin, runner):
    identity = json.loads((root / "runtime_identity.json").read_text())
    assert identity["aiter_pin"] == pin and identity["sglang_pin"] == sgpin
    assert identity["runner_sha256"] == hashlib.sha256(runner.read_bytes()).hexdigest()
    assert identity["triton"] == "3.9.0" and set(identity["source_hashes"]) == set(
        SOURCE_FILES
    )
    assert set(identity["sglang_source_hashes"]) == set(SG_FILES)
    repository = Path(__file__).resolve().parents[1]
    for name, digest in identity["source_hashes"].items():
        assert hashlib.sha256((repository / name).read_bytes()).hexdigest() == digest
        assert (
            hashlib.sha256(
                subprocess.check_output(
                    ["git", "show", pin + ":" + name], cwd=repository
                )
            ).hexdigest()
            == digest
        )
    sgroot = Path(importlib.util.find_spec("sglang").origin).resolve().parents[2]
    assert sgpin == bench.fixture.Writer.__init__.__globals__["SG_PIN"]
    for name, digest in identity["sglang_source_hashes"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(["git", "show", sgpin + ":" + name], cwd=sgroot)
            ).hexdigest()
            == digest
        )
    assert json.loads((root / "cpu_protocol.json").read_text()) == bench.cpu_check()
    cpu = json.loads((root / "cpu_adversaries.json").read_text())
    assert (
        cpu["completed"] is True
        and cpu["GPU_executed"] is cpu["nomination_allowed"] is False
    )
    assert cpu["protocol"] == bench.cpu_check()
    assert cpu["counter_restoration"]["whole_producer_AST_exact"] is True
    assert (
        len(cpu["energy_reader"]["rejected"]) == 22
        and len(cpu["native_reader"]["rejected"]) == 11
    )
    assert cpu["counter_cases"]["segment_cases"] == 32
    assert (
        cpu["startup"]["worker_environment_bound_before_start"]
        is cpu["startup"]["parent_environment_restored"]
        is True
    )
    bounded = json.loads((root / "bounded.json").read_text())
    assert bounded["completed"] is True and bounded["nomination_allowed"] is False
    assert len(bounded["bounded_rows"]) == 2
    spec = bench.fixture.unit.fixtures.Spec("pair-bounded", 168, 3, 512, 131136, 64)
    for fmt, row in zip(("bf16", "fp8-shift4"), bounded["bounded_rows"], strict=True):
        numerical_row(root, row, spec, 0, "adjacency/" + fmt)
        assert row["permanent_revoke"] is True
        numeric(row["revoked_stale_nan"])
        assert row["revoked_stale_nan"]["nonfinite"] is True
    result = json.loads((root / "paired.json").read_text())
    assert result["completed"] is True and "error" not in result
    assert result["aiter_pin"] == pin and result["sglang_pin"] == sgpin
    assert result["baseline_aiter"] == bench.BASE and result["triton"] == "3.9.0"
    assert result["production_sha256"] == {
        name: identity["source_hashes"][name] for name in bench.PRODUCTION
    }
    assert result["diagnostic_only"] is True and result["nomination_allowed"] is False
    assert result["writer_debit"] is True
    assert (
        result["production_alias_migration"]
        is result["production_startup"]
        is result["production_reload"]
        is False
    )
    assert result["CPU"] == bench.cpu_check()
    assert result["hip_visible_devices"] == identity["controller_pair"]
    assert len(result["workers"]) == 2
    for rank, worker in enumerate(result["workers"]):
        assert (
            worker["rank"] == rank
            and worker["hip"] == bench.selector(result["hip_visible_devices"])[rank]
        )
        assert worker["completed"] is True and "error" not in worker
        assert worker == json.loads(
            (root / "paired_workers" / f"worker{rank}.json").read_text()
        )
        assert (
            len(worker["correctness"]) == 4
            and len(worker["blocks"]) == bench.PHASE_COUNT
        )
        own = root / "paired_workers" / f"rank{rank}"
        for group, record in zip(bench.GROUPS, worker["correctness"], strict=True):
            assert record["group"] == group and record["captured_calls"] == 8
            assert (
                record["writer_calls"]
                == record["producer_calls"]
                == record["reduce_calls"]
                == 8
            )
            assert (
                record["diagnostic_counter_timed"] is False and len(record["rows"]) == 4
            )
            for bank, row in enumerate(record["rows"]):
                numerical_row(
                    own, row, bench.fixture.unit.fixtures.PRIMARY, bank, group
                )
        assert (
            len(worker["read_correctness"]) == 12
            and len(worker["read_native"]) == len(worker["read_native_bundles"]) == 4
        )
        assert [(r["bias"], r["bank"]) for r in worker["read_correctness"]] == [
            (bias, bank) for bias in (1, 17, 1) for bank in range(4)
        ]
        for r in worker["read_correctness"]:
            assert (
                r["status"] == "pass"
                and r["exact"]
                is r["per_program_sums"]
                is r["fresh_exact"]
                is r["guards_intact"]
                is True
            )
        for record in worker["read_native"]:
            assert (
                record["pairs"] == 0
                and record["full"] is True
                and record["private_bytes"] == 0
            )
            assert record["static_fma_sites"] == 0
            assert set(record["read_load_opcodes"]) <= {
                "buffer_load_b128",
                "global_load_b128",
            }
            assert sum(record["read_load_opcodes"].values()) == 16
        for saved, record in zip(
            worker["read_native_bundles"], worker["read_native"], strict=True
        ):
            bench.fixture.cache_gate(own, saved)
            assert (
                saved["assembly_sha256"] == record["assembly_sha256"]
                and saved["role"] == "read"
            )
            for name, digest in saved["artifacts"].items():
                assert Path(name).name == name
                assert (
                    hashlib.sha256((own / "native" / name).read_bytes()).hexdigest()
                    == digest
                )
            rawmeta = (own / "native" / saved["metadata_file"]).read_bytes()
            assert hashlib.sha256(rawmeta).hexdigest() == saved["metadata_sha256"]
            metadata = json.loads(rawmeta)
            assert (
                metadata["num_warps"] == 8
                and metadata["num_ctas"] == metadata["num_stages"] == 1
            )
            assert metadata["shared"] <= 32 and metadata["triton_version"] == "3.9.0"
            text = (
                own
                / "native"
                / next(name for name in saved["artifacts"] if name.endswith(".amdgcn"))
            ).read_text()
            assert (
                int(re.search(r"\.vgpr_count:\s+(\d+)", text)[1])
                == saved["vgpr"]
                == record["vgpr"]
            )
            assert (
                int(re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", text)[1])
                == saved["private"]
                == 0
            )
        for ownblock, block in zip(worker["blocks"], result["blocks"], strict=True):
            for key in bench.phase_schedule()[0]:
                assert ownblock[key] == block[key]
            assert ownblock["timing"] == block["workers"][rank]["timing"]
            assert ownblock["audit"] == block["workers"][rank]["audit"]
            assert ownblock["output_gate"] == block["checks"][rank]["output_gate"]
    raw = [
        json.loads(line)
        for line in (root / "paired_power.jsonl").read_text().splitlines()
    ]
    return energy(result, raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--aiter-pin", required=True)
    parser.add_argument("--sglang-pin", required=True)
    parser.add_argument("--runner", type=Path, required=True)
    args = parser.parse_args()
    result = read(args.out, args.aiter_pin, args.sglang_pin, args.runner)
    with (args.out / "paired_review.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    with (args.out / "PAIRED_COMPLETE").open("x") as stream:
        stream.write(
            "BRIEF v1 + Amendment1: private paired screen complete; production ownership remains blocked.\n"
        )
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("phases", "triplets")})
    )


if __name__ == "__main__":
    main()
