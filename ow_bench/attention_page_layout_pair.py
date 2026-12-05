"""BRIEF.md v1 + Amendment1: paired head-major page-layout kernel screen."""

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

import torch

from ow_bench import attention_page_layout as layout
from ow_bench import attention_page_layout_fixture as fm
from ow_bench import hbm_read_pair as pair
from ow_bench.power_sample import PowerSampler

FORMATS = ("fp8-shift4",)
GROUPS = (
    "stock-control",
    "static-reference",
    "static-control",
    "k-head-major",
    "v-head-major",
    "both-head-major",
)
NBYTES = fm.PRIMARY.live * fm.PRIMARY.context * 4 * 64 * 2
PRODUCTION = (
    "aiter/ops/triton/attention/unified_attention.py",
    "aiter/ops/triton/_triton_kernels/attention/unified_attention.py",
    "aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_reduce.py",
    "aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_decode_2h.py",
    "aiter/ops/triton/configs/gfx1250/gluon/attention/unified_attention/DEFAULT.json",
    "aiter/ops/triton/configs/gfx1250/triton/attention/unified_attention/DEFAULT.json",
)
HELPERS = (
    "ow_bench/attention_page_layout.py",
    "ow_bench/attention_page_layout_fixture.py",
    "ow_bench/attention_page_layout_kernel.py",
    "ow_bench/test_attention_page_layout.py",
    "ow_bench/hbm_read_pair.py",
    "ow_bench/hbm_read_mix.py",
    "ow_bench/power_sample.py",
    "ow_bench/attention_decode_sweep.py",
)


def phase_schedule():
    phases = []
    for fmt in FORMATS:
        for round_id in range(2):
            for name in GROUPS if round_id == 0 else reversed(GROUPS):
                baseline = (
                    "stock"
                    if name in ("stock-control", "static-reference")
                    else "static"
                )
                candidate = (
                    "static"
                    if name == "static-reference"
                    else (baseline if name.endswith("control") else name)
                )
                for phase in ("before", "candidate", "after"):
                    phases.append(
                        dict(
                            format=fmt,
                            round=round_id,
                            name=name,
                            phase=phase,
                            selected=candidate if phase == "candidate" else baseline,
                            nbytes=NBYTES,
                        )
                    )
    return phases


def validate_cpu():
    assert fm.CALLS == pair.CALLS == 8 and fm.BANKS == 4
    assert fm.PRIMARY.slots == fm.PRIMARY.live == 168
    assert fm.PRIMARY.split == 2 and NBYTES == 2818572288
    phases = phase_schedule()
    assert len(phases) == len({json.dumps(p, sort_keys=True) for p in phases}) == 36
    assert set(p["selected"] for p in phases) == set(layout.VARIANTS)
    assert all(p["nbytes"] == NBYTES for p in phases)
    assert len([p for p in phases if p["selected"] == "both-head-major"]) == 2
    return dict(
        status="pass",
        phases=36,
        active_partitions=2,
        banks=4,
        graph_calls=8,
        requested_bytes_per_partition=NBYTES,
        fixture=fm.validate_cpu(),
        mirror_bytes_per_partition=4 * 2 * (fm.PRIMARY.pool_pages + 2) * 16384,
        gpu_executed=False,
    )


def output_gate(fixtures, graph):
    for fixture, expected in zip(fixtures, graph["expected"]):
        fm.exact(fixture["call"]["out"], expected, fm.active_mask(fixture))
        layout.prelaunch(fixture)
    return dict(status="pass", exact=True, finite=True, banks=4, guards_intact=True)


def worker(rank, physical, conn, directory):
    try:
        os.environ["HIP_VISIBLE_DEVICES"] = physical
        os.environ["TRITON_CACHE_DIR"] = str(directory / f"tc{rank}")
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.cuda.set_device(0)
        ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
        assert (
            ua.DEVICE_ARCH == "gfx1250"
            and ua._UA_DECODE_2H
            and ua._UA_PRIMARY_DECODE_SPLIT
        )
        result = dict(
            rank=rank,
            hip=physical,
            device=str(torch.cuda.get_device_properties(0)),
            completed=False,
            correctness=[],
            blocks=[],
        )

        def save():
            (directory / f"worker{rank}.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )

        save()
        with torch.no_grad():
            for fmt in FORMATS:
                # All arms retain both storage layouts, avoiding an allocation/idle confound.
                fixtures = [
                    layout.make_fixture(fm.PRIMARY, bank=i, fmt=fmt)
                    for i in range(fm.BANKS)
                ]
                numerical = [
                    layout.validate_fixture(ua, fixture, selected)
                    for fixture in fixtures
                    for selected in layout.VARIANTS[1:]
                ]
                graphs = {
                    selected: layout.group_graph(ua, fixtures, selected)
                    for selected in layout.VARIANTS
                }
                for selected in layout.VARIANTS[1:]:
                    for i, fixture in enumerate(fixtures):
                        fm.parity(
                            graphs[selected]["expected"][i],
                            graphs["stock"]["expected"][i],
                            fm.active_mask(fixture),
                        )
                result["correctness"].append(
                    dict(
                        format=fmt,
                        numeric_rows=numerical,
                        graph_exact=True,
                        group_audits={
                            name: graph["audits"] for name, graph in graphs.items()
                        },
                    )
                )
                save()
                conn.send(dict(kind="ready", rank=rank, format=fmt))
                for identity in (p for p in phase_schedule() if p["format"] == fmt):
                    assert conn.recv() == dict(kind="prepare", identity=identity)
                    selected = graphs[identity["selected"]]
                    probe = pair.mix.event_samples(selected["graph"], pair.CALLS, 3, 4)
                    warm = max(1, math.ceil(1e6 / (probe["median_us"] * pair.CALLS)))
                    pair.mix.event_samples(selected["graph"], pair.CALLS, 1, warm)
                    conn.send(
                        dict(
                            kind="probe",
                            rank=rank,
                            identity=identity,
                            median_us=probe["median_us"],
                        )
                    )
                    command = conn.recv()
                    assert (
                        command["kind"] == "measure" and command["identity"] == identity
                    )
                    assert type(command["inner"]) is int and command["inner"] > 0
                    delay = command["start_epoch_s"] - time.time()
                    assert 0 < delay < 2
                    time.sleep(delay)
                    timing = pair.mix.event_samples(
                        selected["graph"], pair.CALLS, 6, command["inner"]
                    )
                    audit = dict(
                        selected=identity["selected"],
                        graph_calls=8,
                        banks=4,
                        nbytes=NBYTES,
                        format=fmt,
                        spec=asdict(fm.PRIMARY),
                        producer_split=2,
                        mirrors_retained=True,
                        public_metadata_layout="NHD",
                        kernel_only=True,
                    )
                    conn.send(
                        dict(
                            kind="timing",
                            rank=rank,
                            identity=identity,
                            timing=timing,
                            audit=audit,
                        )
                    )
                    assert conn.recv() == dict(kind="check", identity=identity)
                    gate = output_gate(fixtures, selected)
                    result["blocks"].append(
                        dict(**identity, timing=timing, audit=audit, output_gate=gate)
                    )
                    save()
                    conn.send(
                        dict(
                            kind="checked",
                            rank=rank,
                            identity=identity,
                            output_gate=gate,
                        )
                    )
                assert conn.recv() == dict(kind="release", format=fmt)
                del graphs, fixtures, numerical, selected, fixture
            assert len(result["blocks"]) == 36 and len(result["correctness"]) == 1
            result["completed"] = True
            save()
            conn.send(dict(kind="complete", rank=rank))
    except BaseException:
        conn.send(dict(kind="error", rank=rank, traceback=traceback.format_exc()))
        raise
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--power-jsonl", type=Path)
    args = parser.parse_args()
    cpu = validate_cpu()
    if args.cpu_check:
        print(json.dumps(cpu))
        return
    if args.json is None or args.power_jsonl is None:
        parser.error("Require --json and --power-jsonl")
    ids = pair.selector(os.environ["HIP_VISIBLE_DEVICES"])
    assert os.environ["TWIN_BUSY"] == "0"
    assert (
        os.environ.get("AITER_UA_DECODE_2H")
        == os.environ.get("AITER_UA_PRIMARY_DECODE_SPLIT")
        == "1"
    )
    assert os.environ.get("AITER_TRITON_ONLY", "0") == "0"
    root = Path(__file__).resolve().parents[1]
    args.json.parent.mkdir(parents=True, exist_ok=True)
    directory = args.json.parent / (args.json.stem + "_workers")
    directory.mkdir(exist_ok=False)
    result = dict(
        brief="v1",
        amendment=1,
        kind="attention_page_layout_pair",
        completed=False,
        diagnostic_only=True,
        decision_run=True,
        nomination_allowed=False,
        kernel_only=True,
        public_metadata_layout="NHD",
        numerical_bounds_changed=False,
        baseline_aiter=fm.BASELINE,
        aiter_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        production_sha256={
            p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in PRODUCTION
        },
        helper_sha256={
            p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in HELPERS
        },
        hip=torch.version.hip,
        torch=torch.__version__,
        triton=pair.mix.triton.__version__,
        same_card_basis="Controller lane maps adjacent even/odd HIP IDs to one physical card",
        hip_visible_devices=",".join(ids),
        runner_twin_busy=0,
        active_partitions=2,
        power_physical_hip=ids[0],
        power_streams=1,
        fixed_rms_limit=0.002,
        gross_saving_floor_pct=2.0,
        cpu=cpu,
        schedule=phase_schedule(),
        blocks=[],
        idle=[],
        workers=[],
        qualification="Kernel-only producer hook with owned PHTD mirrors and public NHD metadata. Paired requested KV bytes, gross socket J, above-idle J and time; no serving dispatch, hardware-counter bytes or ITL gain.",
    )

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    original = os.environ["HIP_VISIBLE_DEVICES"]
    os.environ["HIP_VISIBLE_DEVICES"] = ids[0]
    try:
        sampler = PowerSampler(args.power_jsonl)
    finally:
        os.environ["HIP_VISIBLE_DEVICES"] = original
    pair.run_workers(
        worker,
        ids,
        FORMATS,
        phase_schedule(),
        "format",
        directory,
        sampler,
        result,
        save,
        idle_seconds=10,
    )


if __name__ == "__main__":
    main()
