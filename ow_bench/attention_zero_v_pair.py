"""BRIEF v1 + Amendment1: paired gross socket J with the ordered writer debit.

This is a private steady-state screen. Synthetic QK adjacency approximates
the benchmark KV counters; production startup/reload/alias migration are
absent and serving scope remains blocked even after an energy win.
"""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

from ow_bench import attention_read_pair as read
from ow_bench import attention_zero_v_pair_fixture as fixture
from ow_bench.hbm_read_pair import run_workers, selector
from ow_bench.power_sample import PowerSampler

BASE = "f409f7cca7247b5ae5abc1f396dae883acaafbb3"
GROUPS = (
    "adjacency/bf16",
    "adjacency/fp8-shift4",
    "no-zero/bf16",
    "no-zero/fp8-shift4",
)
NBYTES = 2818572288
PHASE_COUNT = 54
PRODUCTION = read.PRODUCTION


class LaneProcess:
    """Bind a spawned child's lane/cache before it imports GPU modules."""

    def __init__(self, process, physical, cache):
        self.process, self.physical, self.cache = process, physical, cache

    def start(self):
        with patch.dict(
            os.environ,
            HIP_VISIBLE_DEVICES=self.physical,
            TRITON_CACHE_DIR=str(self.cache),
        ):
            self.process.start()

    def __getattr__(self, name):
        return getattr(self.process, name)


class LaneContext:
    def __init__(self, context):
        self.context = context

    def Pipe(self):
        return self.context.Pipe()

    def Process(self, *, target, args):
        rank, physical, _, directory = args
        assert rank in (0, 1) and physical.isdigit()
        return LaneProcess(
            self.context.Process(target=target, args=args),
            physical,
            directory / f"tc{rank}",
        )


def phase_schedule():
    return [
        dict(
            group=group,
            round=round_id,
            name=name,
            phase=phase,
            selected=(
                "read"
                if name == "read-control"
                else (
                    "candidate"
                    if name == "omission" and phase == "candidate"
                    else "stock"
                )
            ),
            nbytes=NBYTES,
        )
        for group in GROUPS
        for round_id in (range(2) if group.startswith("adjacency/") else range(1))
        for name in (
            ("read-control", "stock-control", "omission")
            if round_id == 0
            else ("omission", "stock-control", "read-control")
        )
        for phase in ("before", "candidate", "after")
    ]


def cpu_check():
    fixture.unit.fixtures.validate_cpu()
    assert NBYTES == read.NBYTES
    assert len(phase_schedule()) == PHASE_COUNT
    signatures = []
    for group in GROUPS:
        workload, fmt = group.split("/")
        for bank in range(4):
            zero = fixture.patterns(bank, workload)
            assert zero.shape == (168, 2, 512)
            assert not zero[0, :, -1].any()
            for segment in range(2):
                z = zero[:, :, segment * 256 : (segment + 1) * 256].reshape(336, 256)
                fixture.pattern.rounded_probability_oracle(z, segment)
            signatures.append(
                dict(
                    group=group,
                    bank=bank,
                    pattern_sha256=hashlib.sha256(zero.tobytes()).hexdigest(),
                )
            )
    return dict(
        status="pass",
        phases=PHASE_COUNT,
        groups=list(GROUPS),
        banks=4,
        graph_calls=8,
        stock_requested_KV_bytes=NBYTES,
        pattern_signatures=signatures,
        GPU_executed=False,
    )


def owned_event_samples(group, repeats, inner):
    with ExitStack() as stack:
        for f in group.get("fixtures", []):
            stack.enter_context(f["owner"].trusted_submission())
        return read.pair.mix.event_samples(group["graph"], 8, repeats, inner)


def make_group(fixtures, candidate):
    retained = []
    # Warm the full graph's kernels and allocation paths outside capture.
    for f in fixtures:
        fixture.launch(f, candidate, keep=False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with ExitStack() as stack:
        for f in fixtures:
            stack.enter_context(f["owner"].trusted_submission(capture=True))
        with torch.cuda.graph(graph):
            for i in range(8):
                retained.append(fixture.launch(fixtures[i % 4], candidate, keep=False))
    group = dict(graph=graph, fixtures=fixtures, retained=retained)
    with ExitStack() as stack:
        for f in fixtures:
            stack.enter_context(f["owner"].trusted_submission())
        graph.replay()
    torch.cuda.synchronize()
    group["expected"] = [f["call"]["out"].clone() for f in fixtures]
    check(group)
    return group


def check(group):
    for f, expected in zip(group["fixtures"], group["expected"], strict=True):
        out = f["call"]["out"]
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        assert bool(torch.isfinite(out.float()).all())
        assert f["owner"].state == "armed" and int(f["ownership_enable"].item()) == 1
        fixture.unit.fixtures.prelaunch(f)
        fixture.unit.certificate_guards(f)
        f["runtime"].guards()
        f["writer"].guards()
    return dict(
        status="pass",
        exact=True,
        finite=True,
        banks=4,
        guards_intact=True,
        owner_live=True,
        writer_debit=True,
    )


def check_read(group):
    for control in group["controls"]:
        read.pair.mix.check_outputs(control["pool"], control["bank"], NBYTES // 4, 1)
    return dict(status="pass", exact=True, banks=4, guards_intact=True)


def worker(rank, physical, conn, directory):
    try:
        os.environ["HIP_VISIBLE_DEVICES"] = physical
        os.environ["TRITON_CACHE_DIR"] = str(directory / f"tc{rank}")
        ownroot = directory / f"rank{rank}"
        ownroot.mkdir(exist_ok=False)
        os.environ["CODEXA_REQ47_OUT"] = str(ownroot)
        os.environ["CODEXA_REQ47_PHASE"] = "paired"
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert (
            torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1250"
        )
        assert triton.__version__ == "3.9.0"
        torch.cuda.set_device(0)
        result = dict(
            rank=rank, hip=physical, completed=False, correctness=[], blocks=[]
        )

        def save():
            (directory / f"worker{rank}.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )

        save()
        reference = read.make_read_graph()
        result["read_correctness"], result["read_native"] = (
            reference["replays"],
            reference["compiler"],
        )
        result["read_native_bundles"] = [
            fixture.save_native(control["binary"], "read")
            for control in reference["controls"]
        ]
        for groupname in GROUPS:
            workload, fmt = groupname.split("/")
            fs = [
                fixture.make_fixture(fixture.unit.fixtures.PRIMARY, i, fmt, workload)
                for i in range(4)
            ]
            rows = []
            for f in fs:
                row, _ = fixture.validate(f)
                fixture.native_gate(ownroot, row)
                rows.append(row)
            groups = dict(
                stock=make_group(fs, False),
                candidate=make_group(fs, True),
                read=reference,
            )
            # Both composed graphs share output backing. Establish each
            # immutable per-arm baseline after a replay of that same arm.
            for name in ("stock", "candidate"):
                with ExitStack() as stack:
                    for f in fs:
                        stack.enter_context(f["owner"].trusted_submission())
                    groups[name]["graph"].replay()
                torch.cuda.synchronize()
                groups[name]["expected"] = [f["call"]["out"].clone() for f in fs]
                check(groups[name])
            result["correctness"].append(
                dict(
                    group=groupname,
                    rows=rows,
                    captured_calls=8,
                    writer_calls=8,
                    producer_calls=8,
                    reduce_calls=8,
                    diagnostic_counter_timed=False,
                )
            )
            save()
            conn.send(dict(kind="ready", rank=rank, group=groupname))
            for identity in (p for p in phase_schedule() if p["group"] == groupname):
                assert conn.recv() == dict(kind="prepare", identity=identity)
                selected = groups[identity["selected"]]
                probe = owned_event_samples(selected, 3, 4)
                inner = max(1, math.ceil(1e6 / (probe["median_us"] * 8)))
                owned_event_samples(selected, 1, inner)
                conn.send(
                    dict(
                        kind="probe",
                        rank=rank,
                        identity=identity,
                        median_us=probe["median_us"],
                    )
                )
                command = conn.recv()
                assert command["kind"] == "measure" and command["identity"] == identity
                delay = command["start_epoch_s"] - time.time()
                assert (
                    0 < delay < 2
                    and type(command["inner"]) is int
                    and command["inner"] > 0
                )
                time.sleep(delay)
                timing = owned_event_samples(selected, 6, command["inner"])
                audit = dict(
                    selected=identity["selected"],
                    graph_calls=8,
                    banks=4,
                    nbytes=NBYTES,
                    group=groupname,
                    writer_calls_per_graph=0 if identity["selected"] == "read" else 8,
                    live_owner_flag=identity["selected"] == "candidate",
                    diagnostic_counter_timed=False,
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
                gate = (
                    check_read(selected)
                    if identity["selected"] == "read"
                    else check(selected)
                )
                result["blocks"].append(
                    dict(**identity, timing=timing, audit=audit, output_gate=gate)
                )
                save()
                conn.send(
                    dict(kind="checked", rank=rank, identity=identity, output_gate=gate)
                )
            assert conn.recv() == dict(kind="release", group=groupname)
            # No graph or buffer is returned to another owner during this job.
            # Permanently revoke only after the last trusted replay completes.
            for f in fs:
                f["owner"].export()
            del groups, fs, f, selected, row, rows
            torch.cuda.empty_cache()
        assert len(result["blocks"]) == PHASE_COUNT and len(result["correctness"]) == 4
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
    parser.add_argument("--bounded", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    cpu = cpu_check()
    if args.cpu_check:
        with (args.out / "cpu_protocol.json").open("x") as stream:
            json.dump(cpu, stream, indent=2)
        return
    os.environ["CODEXA_REQ47_OUT"] = str(args.out)
    if args.bounded:
        result = fixture.bounded(args.out)
        with (args.out / "bounded.json").open("x") as stream:
            json.dump(result, stream, indent=2)
        return
    assert (args.out / "bounded.json").exists()
    assert json.loads((args.out / "bounded.json").read_text())["completed"] is True
    assert os.environ["TWIN_BUSY"] == "0"
    ids = selector(os.environ["HIP_VISIBLE_DEVICES"])
    root = Path(__file__).resolve().parents[1]
    production = {}
    for name in PRODUCTION:
        current = (root / name).read_bytes()
        assert current == subprocess.check_output(
            ["git", "show", BASE + ":" + name], cwd=root
        )
        production[name] = hashlib.sha256(current).hexdigest()
    sgroot = Path(importlib.util.find_spec("sglang").origin).resolve().parents[2]
    result = dict(
        brief="v1 + Amendment1",
        completed=False,
        kind="attention_zero_v_pair",
        baseline_aiter=BASE,
        aiter_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        sglang_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=sgroot, text=True
        ).strip(),
        production_sha256=production,
        hip_visible_devices=",".join(ids),
        runner_twin_busy=0,
        power_streams=1,
        power_physical_hip=ids[0],
        active_partitions=2,
        triton=triton.__version__,
        CPU=cpu,
        diagnostic_only=True,
        nomination_allowed=False,
        writer_debit=True,
        production_alias_migration=False,
        production_startup=False,
        production_reload=False,
        origin="synthetic_QK_patterns_approximating_benchmark_random_id_KV_adjacency",
        blocks=[],
        idle=[],
        workers=[],
    )

    def save():
        (args.out / "paired.json").write_text(json.dumps(result, indent=2) + "\n")

    save()
    directory = args.out / "paired_workers"
    directory.mkdir(exist_ok=False)
    original = os.environ["HIP_VISIBLE_DEVICES"]
    os.environ["HIP_VISIBLE_DEVICES"] = ids[0]
    try:
        sampler = PowerSampler(args.out / "paired_power.jsonl")
    finally:
        os.environ["HIP_VISIBLE_DEVICES"] = original
    # The immutable coordinator still owns pipes, overlap and timing. Only
    # its spawn boundary is wrapped: worker-side assignment is too late if
    # importing this module probes the device architecture in a fresh child.
    spawn = read.pair.mp.get_context("spawn")
    with patch.object(
        read.pair,
        "mp",
        SimpleNamespace(
            get_context=lambda name: LaneContext(spawn) if name == "spawn" else None
        ),
    ):
        run_workers(
            worker,
            ids,
            GROUPS,
            phase_schedule(),
            "group",
            directory,
            sampler,
            result,
            save,
        )


if __name__ == "__main__":
    main()
