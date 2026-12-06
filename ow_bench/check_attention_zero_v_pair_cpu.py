"""BRIEF v1 + Amendment1: CPU source/protocol adversaries, never GPU proof.

The nominal energy data and code objects below are explicitly fabricated
reader inputs. Native execution, arithmetic and cap energy remain box gates.
"""

import argparse
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
from unittest.mock import patch

from ow_bench import attention_zero_v_pair as bench
from ow_bench import check_attention_zero_v_pair_result as reader


def restored_counter():
    root = Path(__file__).parent
    original = next(
        n
        for n in ast.parse(
            (root / "attention_zero_v_prefetch_kernel.py").read_text()
        ).body
        if isinstance(n, ast.FunctionDef)
    )
    diagnostic = next(
        n
        for n in ast.parse((root / "attention_zero_v_pair_counter.py").read_text()).body
        if isinstance(n, ast.FunctionDef)
    )
    restored = deepcopy(diagnostic)
    restored.name = original.name
    restored.args.args = [a for a in restored.args.args if a.arg != "page_stats_ptr"]

    def stat(n):
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            return all(
                isinstance(t, ast.Name) and t.id.startswith("stat_") for t in targets
            )
        return (
            isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and ast.unparse(n.value.func) == "tl.store"
            and ast.unparse(n.value.args[0]).startswith("page_stats_ptr")
        )

    restored.body = [n for n in restored.body if not stat(n)]
    loop = next(n for n in restored.body if isinstance(n, ast.For))
    loop.body = [
        n
        for n in loop.body
        if not (
            isinstance(n, ast.If)
            and ast.unparse(n.test) == "(j + 1) * TILE <= seq_len"
            and all(stat(c) or isinstance(c, ast.If) for c in n.body)
        )
    ]
    restored.decorator_list = deepcopy(original.decorator_list)
    assert ast.dump(restored, include_attributes=False) == ast.dump(
        original, include_attributes=False
    )
    return dict(whole_producer_AST_exact=True, diagnostic_counter_timed=False)


def synthetic_energy(saving=4.0, overhead=0.0, watts=1600):
    """Invented 1-Hz socket observations with mathematically matched events."""
    result = dict(
        hip_visible_devices="0,1",
        power_streams=1,
        power_physical_hip="0",
        active_partitions=2,
        runner_twin_busy=0,
        idle=[],
        blocks=[],
    )
    raw, cursor = [], 1000.0

    def samples(start, end, power):
        for i in range(1, int(end - start)):
            raw.append(
                dict(
                    status="pass",
                    start_epoch_s=start + i,
                    end_epoch_s=start + i + 0.05,
                    out=dict(
                        gpu_data=[
                            dict(
                                gpu=0,
                                power=dict(socket_power=dict(unit="W", value=power)),
                                clock=dict(
                                    gfx_0=dict(clk=dict(unit="MHz", value=1300)),
                                    gfx_1=dict(clk=dict(unit="MHz", value=1300)),
                                ),
                            )
                        ]
                    ),
                )
            )

    for group in bench.GROUPS:
        result["idle"].append(
            dict(group=group, after=False, start_epoch_s=cursor, end_epoch_s=cursor + 8)
        )
        samples(cursor, cursor + 8, 1000)
        cursor += 13
        for identity in (p for p in bench.phase_schedule() if p["group"] == group):
            scale = 1.0
            if identity["selected"] == "candidate":
                scale += (-saving if group.startswith("adjacency/") else overhead) / 100
            duration = 12 * scale
            start, end = cursor, cursor + duration
            rows, checks = [], []
            for rank in range(2):
                us = duration * 1e6 / 48000
                timing = dict(
                    start_epoch_s=start,
                    end_epoch_s=end,
                    repeats=6,
                    inner=1000,
                    graph_calls=8,
                    samples_us=[us] * 6,
                    median_us=us,
                    total_calls=48000,
                    event_ms=us * 48000 / 1000,
                )
                selected = identity["selected"]
                audit = dict(
                    selected=selected,
                    graph_calls=8,
                    banks=4,
                    nbytes=bench.NBYTES,
                    group=group,
                    writer_calls_per_graph=0 if selected == "read" else 8,
                    live_owner_flag=selected == "candidate",
                    diagnostic_counter_timed=False,
                )
                gate = dict(status="pass", exact=True, banks=4, guards_intact=True)
                if selected != "read":
                    gate.update(finite=True, owner_live=True, writer_debit=True)
                rows.append(
                    dict(
                        kind="timing",
                        rank=rank,
                        identity=identity,
                        timing=timing,
                        audit=audit,
                    )
                )
                checks.append(
                    dict(kind="checked", rank=rank, identity=identity, output_gate=gate)
                )
            geometry = bench.read.pair.pair_geometry(rows)
            result["blocks"].append(
                dict(**identity, workers=rows, checks=checks, pair=geometry)
            )
            samples(start, end, watts)
            cursor = end + 5
        result["idle"].append(
            dict(group=group, after=True, start_epoch_s=cursor, end_epoch_s=cursor + 8)
        )
        samples(cursor, cursor + 8, 1000)
        cursor += 13
    return result, raw


def expect_rejected(label, function, rejected):
    try:
        function()
    except (AssertionError, ValueError, KeyError, StopIteration):
        rejected.append(label)
    else:
        raise AssertionError("Adversary accepted: " + label)


def energy_adversaries():
    result, raw = synthetic_energy()
    valid = reader.energy(result, raw)
    assert valid["paired_screen_pass"] and valid["verdict"] == "PRIVATE_PAIRED_WIN"
    assert valid["nomination_allowed"] is False
    # 1600 W * 12 s / (2 * 48000); socket power and idle counted once.
    assert abs(valid["phases"][0]["gross_j_per_logical_partition_call"] - 0.2) < 1e-12
    assert (
        abs(valid["phases"][0]["above_idle_j_per_logical_partition_call"] - 0.075)
        < 1e-12
    )
    rejected = []
    for label, mutate in (
        ("second power stream", lambda r: r.update(power_streams=2)),
        ("twin job", lambda r: r.update(runner_twin_busy=1)),
        ("non-lane pair", lambda r: r.update(hip_visible_devices="0,3")),
        ("missing phase", lambda r: r["blocks"].pop()),
        (
            "duplicate phase",
            lambda r: r["blocks"].__setitem__(1, deepcopy(r["blocks"][0])),
        ),
        ("missing idle", lambda r: r["idle"].pop()),
        (
            "unequal calls",
            lambda r: r["blocks"][0]["workers"][1]["timing"].update(inner=999),
        ),
        (
            "event mismatch",
            lambda r: r["blocks"][0]["workers"][0]["timing"].update(event_ms=10),
        ),
        (
            "median mismatch",
            lambda r: r["blocks"][0]["workers"][0]["timing"].update(median_us=10),
        ),
        (
            "writer omitted",
            lambda r: r["blocks"][6]["workers"][0]["audit"].update(
                writer_calls_per_graph=0
            ),
        ),
        (
            "counter timed",
            lambda r: r["blocks"][7]["workers"][0]["audit"].update(
                diagnostic_counter_timed=True
            ),
        ),
        (
            "owner flag absent",
            lambda r: r["blocks"][7]["workers"][0]["audit"].update(
                live_owner_flag=False
            ),
        ),
        (
            "bad output",
            lambda r: r["blocks"][0]["checks"][0]["output_gate"].update(exact=False),
        ),
        (
            "forged pair summary",
            lambda r: r["blocks"][0]["pair"].update(overlap_fraction=1.1),
        ),
    ):
        altered = deepcopy(result)
        mutate(altered)
        expect_rejected(label, lambda: reader.energy(altered, raw), rejected)
    for factor in (0.75, 1.25):
        altered = deepcopy(result)
        block = altered["blocks"][0]
        timing = block["workers"][0]["timing"]
        timing["samples_us"][0] *= factor
        timing["event_ms"] = sum(timing["samples_us"]) * 8 * timing["inner"] / 1000
        # Keep the geometry honest so a low outlier is rejected by the
        # explicit two-sided sample gate rather than a forged summary.
        if factor < 1:
            block["pair"] = bench.read.pair.pair_geometry(block["workers"])
        expect_rejected(
            "sample outlier " + str(factor),
            lambda: reader.energy(altered, raw),
            rejected,
        )
    for label, mutate in (
        ("wrong physical socket", lambda r: r[0]["out"]["gpu_data"][0].update(gpu=1)),
        (
            "socket counted twice",
            lambda r: r[0]["out"]["gpu_data"].append(
                deepcopy(r[0]["out"]["gpu_data"][0])
            ),
        ),
        (
            "bad power units",
            lambda r: r[0]["out"]["gpu_data"][0]["power"]["socket_power"].update(
                unit="mW"
            ),
        ),
        (
            "nonfinite power",
            lambda r: r[0]["out"]["gpu_data"][0]["power"]["socket_power"].update(
                value=float("nan")
            ),
        ),
        ("duplicate sample", lambda r: r.insert(1, deepcopy(r[0]))),
        ("missing active samples", lambda r: r.__delitem__(slice(7, 17))),
    ):
        altered = deepcopy(raw)
        mutate(altered)
        expect_rejected(label, lambda: reader.energy(result, altered), rejected)
    verdicts = []
    for saving, overhead, watts, expected in (
        (1, 0, 1600, "INCONCLUSIVE"),
        (4, 0, 1500, "INCONCLUSIVE"),
        (-4, 0, 1600, "PARK_QUALIFIED_LOSS"),
        (4, 4, 1600, "PARK_NO_ZERO_OVERHEAD"),
    ):
        r, p = synthetic_energy(saving, overhead, watts)
        v = reader.energy(r, p)
        assert v["verdict"] == expected and not v["paired_screen_pass"]
        verdicts.append(expected)
    return dict(
        nominal_socket_J_exact=True,
        rejected=rejected,
        nonwinning_verdicts=verdicts,
        inputs_fabricated=True,
    )


def native_adversaries():
    f = bench.fixture
    rejected = []
    with tempfile.TemporaryDirectory(prefix="codexA_pair_native_cpu_") as tmp:
        root = Path(tmp)
        cache = root / "cache"
        cache.mkdir()
        metadata = dict(
            hash="c" * 64,
            name="paired_cpu",
            num_warps=1,
            num_ctas=1,
            num_stages=3,
            shared=8192,
            target=dict(backend="hip", arch="gfx1250", warp_size=32),
            triton_version="3.9.0",
            global_scratch_size=0,
            profile_scratch_size=0,
        )
        asm = dict(
            ttir="cpu ttir",
            ttgir="cpu ttgir",
            llir="cpu llir",
            amdgcn=".vgpr_count: 434\n.amdhsa_private_segment_fixed_size 0\n",
            hsaco=b"FABRICATED CPU TEST CODE OBJECT",
        )
        (cache / "kernel.json").write_text(json.dumps(metadata))
        for suffix, text in asm.items():
            (cache / ("kernel." + suffix)).write_bytes(
                text.encode() if isinstance(text, str) else text
            )
        binary = NS(
            name=metadata["name"],
            hash=metadata["hash"],
            metadata=NS(**metadata),
            asm=asm,
            metadata_group={p.name: str(p) for p in cache.iterdir()},
        )
        with patch.object(f.unit.triton, "__version__", "3.9.0"), patch.dict(
            f.os.environ, CODEXA_REQ47_OUT=tmp
        ):
            saved = f.save_native(binary, "candidate")
            f.cache_gate(root, saved)
            assert f.save_native(binary, "candidate") == saved
            for field, value in (
                ("num_ctas", 2),
                ("num_stages", 2),
                ("num_warps", 2),
                ("shared", 4096),
                ("name", "wrong"),
                ("triton_version", "3.8.0"),
                ("global_scratch_size", 4),
                ("hash", "d" * 64),
                ("target", dict(backend="hip", arch="gfx942", warp_size=64)),
            ):
                modified = deepcopy(metadata)
                modified[field] = value
                name = saved["cache_metadata_file"]
                payload = json.dumps(modified).encode()
                (root / "native" / name).write_bytes(payload)
                altered = deepcopy(saved)
                altered["cache_metadata_sha256"] = hashlib.sha256(payload).hexdigest()
                expect_rejected(
                    "cache metadata " + field,
                    lambda: f.cache_gate(root, altered),
                    rejected,
                )
            (root / "native" / saved["cache_metadata_file"]).write_text(
                json.dumps(metadata)
            )
            altered = deepcopy(saved)
            altered["cache_payloads"]["ttir"] = "e" * 64
            expect_rejected(
                "cache IR join", lambda: f.cache_gate(root, altered), rejected
            )
            altered = deepcopy(saved)
            altered["code_object_file"] = "../escape.hsaco"
            expect_rejected(
                "code object path escape", lambda: f.cache_gate(root, altered), rejected
            )
    return dict(
        nominal_cache_join=True, rejected=rejected, compiled_objects_fabricated=True
    )


def counter_cases():
    count = 0
    for live, pages in ((3, 8), (168, 512)):
        for bank in range(4):
            for workload in ("adjacency", "no-zero"):
                z = bench.fixture.patterns(bank, workload, live, pages)
                values, segments = bench.fixture.expected_counts(z)
                assert values.shape == (live, 2, 2, 12)
                for segment in range(2):
                    v = z[
                        :, :, segment * (pages // 2) : (segment + 1) * (pages // 2)
                    ].reshape(2 * live, pages // 2)
                    c = segments[segment]
                    # Deliberately independent scalar transitions/run identities.
                    total = sum(
                        int(row[j] and row[j - 1])
                        for row in v
                        for j in range(1, len(row))
                    )
                    assert c["zero_to_zero"] == total
                    assert c["full_pages"] == live * pages
                    assert c["zero_pair_pages"] == c["zero_runs"] + c["zero_to_zero"]
                    assert c["predictor_skipped_v_pages"] == c["zero_pair_pages"] - c[
                        "zero_runs"
                    ] + (c["first_zero"] if segment == 0 else 0)
                    assert c["actual_omitted_v_pages"] == c["predictor_skipped_v_pages"]
                    assert c["unknown_zero_pair_pages"] == 0
                    if live == 168:
                        existing = bench.fixture.pattern.counters(v, segment)
                        assert all(c[k] == x for k, x in existing.items())
                    count += 1
    return dict(
        segment_cases=count, primary_and_bounded=True, actual_source_oracles=True
    )


def startup_cases():
    records = []

    class Process:
        def start(self):
            records.append(
                dict(
                    hip=os.environ["HIP_VISIBLE_DEVICES"],
                    cache=os.environ["TRITON_CACHE_DIR"],
                )
            )

    class Context:
        def Process(self, *, target, args):
            return Process()

    with patch.dict(
        os.environ, HIP_VISIBLE_DEVICES="6,7", TRITON_CACHE_DIR="parent-cache"
    ):
        for rank, physical in enumerate(("6", "7")):
            p = bench.LaneContext(Context()).Process(
                target=None, args=(rank, physical, None, Path("/tmp/pair-cpu"))
            )
            p.start()
            assert records[-1] == dict(hip=physical, cache=f"/tmp/pair-cpu/tc{rank}")
            assert os.environ["HIP_VISIBLE_DEVICES"] == "6,7"
            assert os.environ["TRITON_CACHE_DIR"] == "parent-cache"
    return dict(
        status="pass",
        worker_environment_bound_before_start=True,
        parent_environment_restored=True,
        records=records,
        process_start_emulated=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = dict(
        brief="v1 + Amendment1",
        completed=True,
        protocol=bench.cpu_check(),
        counter_restoration=restored_counter(),
        counter_cases=counter_cases(),
        startup=startup_cases(),
        energy_reader=energy_adversaries(),
        native_reader=native_adversaries(),
        GPU_executed=False,
        nomination_allowed=False,
    )
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(
        json.dumps(
            dict(
                completed=True,
                CPU_ONLY=True,
                rejected_energy=len(result["energy_reader"]["rejected"]),
                rejected_native=len(result["native_reader"]["rejected"]),
            )
        )
    )


if __name__ == "__main__":
    main()
