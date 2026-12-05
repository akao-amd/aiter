"""BRIEF.md v1 + Amendment1: two coordinated read workers on one controller lane.

Uses the immutable REQ17r1 kernel/guards. One physical-card power stream
covers the two workers; requested bytes and completed calls are added once.
No power/clock settings, background jobs or serving nominations are made.
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
import traceback

from ow_bench import hbm_read_mix as mix
from ow_bench.power_sample import PowerSampler

BASELINE = "40c2bdd475e5b0b726394e65e3e1bc460606396e"
HELPER_SHA = "173689d823fe41eaa91b2b6e5d22245b2f770a030c0c7ed36f184aa1c8965140"
NAMES = {"stock-control": 0, "fma4": 4}
SIZES = mix.SIZES
CALLS = 8


def selector(value):
    ids = value.split(",")
    if len(ids) != 2 or any(not v.isdigit() for v in ids) or len(set(ids)) != 2:
        raise ValueError("Controller must expose exactly two distinct lane HIP IDs")
    a, b = map(int, ids)
    if a % 2 or b != a + 1:
        raise ValueError("Require the controller lane's adjacent even/odd pair")
    return ids


def phase_schedule():
    return [
        dict(
            nbytes=size,
            round=round_id,
            name=name,
            phase=phase,
            selected=name if phase == "candidate" else "stock",
            pairs=NAMES[name] if phase == "candidate" else 0,
        )
        for size in SIZES
        for round_id in range(2)
        for name in (tuple(NAMES) if round_id == 0 else tuple(NAMES)[::-1])
        for phase in ("before", "candidate", "after")
    ]


def receive(conn, process, timeout=240):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if conn.poll(0.25):
            record = conn.recv()
            if record.get("kind") == "error":
                raise RuntimeError(record["traceback"])
            return record
        if not process.is_alive():
            raise RuntimeError(
                f"Read worker exited before protocol result: {process.exitcode}"
            )
    raise TimeoutError("Read worker protocol deadline exceeded")


def worker(rank, physical_id, conn, directory):
    """Each worker owns one CUDA context, cache and GPU allocation lifecycle."""
    try:
        os.environ["HIP_VISIBLE_DEVICES"] = physical_id
        os.environ["TRITON_CACHE_DIR"] = str(directory / f"tc{rank}")
        torch = mix.torch
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.cuda.set_device(0)
        result = dict(
            rank=rank,
            hip=physical_id,
            device=str(torch.cuda.get_device_properties(0)),
            correctness=[],
            compiler=[],
            blocks=[],
            completed=False,
        )

        def save():
            (directory / f"worker{rank}.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )

        save()
        for n in (*mix.TAIL_LENGTHS, *(s // 4 for s in SIZES)):
            pool = torch.empty(n + 2 * mix.GUARD, dtype=torch.float32, device="cuda")
            pool[: mix.GUARD].fill_(float("nan"))
            pool[-mix.GUARD :].fill_(float("nan"))
            x = pool[mix.GUARD : -mix.GUARD]
            mix.fill_pattern[(math.ceil(n / 4096),)](x, n, 1, TILE=4096, num_warps=4)
            controls = {
                name: mix.make_graph(pool, n, pairs, CALLS)
                for name, pairs in (("stock", 0), *NAMES.items())
            }
            for name, control in controls.items():
                pairs = control["audit"]["pairs"]
                result["compiler"].append(
                    dict(
                        n=n,
                        name=name,
                        **mix.compiler_record(
                            control["binary"], pairs, n % mix.BLOCK == 0
                        ),
                    )
                )
                for bias in (1, 17, 1):
                    mix.fill_pattern[(math.ceil(n / 4096),)](
                        x, n, bias, TILE=4096, num_warps=4
                    )
                    control["bank"].fill_(mix.SENTINEL)
                    audit = mix.guard_launch(
                        x, control["bank"][1:-1], n, pairs, n % mix.BLOCK == 0
                    )
                    mix.read_mix[tuple(audit["grid"])](
                        x,
                        control["bank"][1:-1],
                        n,
                        pairs,
                        BLOCK=mix.BLOCK,
                        MIX=bool(pairs),
                        FULL=audit["full"],
                        num_warps=mix.WARPS,
                        num_stages=1,
                    )
                    eager = mix.check_outputs(pool, control["bank"], n, bias)
                    control["bank"].fill_(mix.SENTINEL)
                    control["graph"].replay()
                    replay = mix.check_outputs(pool, control["bank"], n, bias)
                    result["correctness"].append(
                        dict(
                            n=n,
                            name=name,
                            bias=bias,
                            eager=eager,
                            replay=replay,
                            audit=audit,
                        )
                    )
            save()
            if n * 4 not in SIZES:
                del controls, x, pool
                continue
            conn.send(dict(kind="ready", rank=rank, nbytes=n * 4))
            for identity in [p for p in phase_schedule() if p["nbytes"] == n * 4]:
                command = conn.recv()
                assert command == dict(kind="prepare", identity=identity)
                control = controls[identity["selected"]]
                audit = mix.guard_launch(
                    x, control["bank"][1:-1], n, identity["pairs"], True
                )
                control["bank"].fill_(mix.SENTINEL)
                probe = mix.event_samples(control["graph"], CALLS, 3, 4)
                warm = max(1, math.ceil(1e6 / (probe["median_us"] * CALLS)))
                mix.event_samples(control["graph"], CALLS, 1, warm)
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
                inner = command["inner"]
                target = command["start_epoch_s"]
                assert type(inner) is int and inner > 0 and 0 < target - time.time() < 2
                time.sleep(max(0, target - time.time()))
                timing = mix.event_samples(control["graph"], CALLS, 6, inner)
                # No further GPU activity until both workers complete this phase.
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
                gate = mix.check_outputs(pool, control["bank"], n, 1)
                result["blocks"].append(
                    dict(**identity, timing=timing, audit=audit, output_gate=gate)
                )
                save()
                conn.send(
                    dict(kind="checked", rank=rank, identity=identity, output_gate=gate)
                )
            assert conn.recv() == dict(kind="release", nbytes=n * 4)
            del controls, x, pool
        assert (
            len(result["correctness"]) == 90
            and len(result["compiler"]) == 30
            and len(result["blocks"]) == 24
        )
        result["completed"] = True
        save()
        conn.send(dict(kind="complete", rank=rank))
    except BaseException:
        conn.send(dict(kind="error", rank=rank, traceback=traceback.format_exc()))
        raise
    finally:
        conn.close()


def pair_geometry(rows):
    assert len(rows) == 2 and {r["rank"] for r in rows} == {0, 1}
    rows = sorted(rows, key=lambda r: r["rank"])
    identity = rows[0]["identity"]
    assert rows[1]["identity"] == identity
    t = [r["timing"] for r in rows]
    start = min(v["start_epoch_s"] for v in t)
    end = max(v["end_epoch_s"] for v in t)
    overlap_start = max(v["start_epoch_s"] for v in t)
    overlap_end = min(v["end_epoch_s"] for v in t)
    elapsed = end - start
    overlap = max(0, overlap_end - overlap_start)
    assert (
        elapsed > 0 and overlap / elapsed >= 0.95
    ), "Workers did not stay concurrently busy"
    counts = []
    duties = []
    for timing in t:
        assert (
            timing["repeats"] == 6
            and timing["graph_calls"] == CALLS
            and len(timing["samples_us"]) == 6
        )
        count = timing["inner"] * timing["graph_calls"] * timing["repeats"]
        assert timing["total_calls"] == count and count > 0
        expected = [v * CALLS * timing["inner"] / 1000 for v in timing["samples_us"]]
        assert all(math.isfinite(v) and v > 0 for v in expected)
        assert math.isclose(sum(expected), timing["event_ms"], rel_tol=1e-9)
        duty = timing["event_ms"] / 1000 / elapsed
        assert 0.90 <= duty <= 1.01
        counts.append(count)
        duties.append(duty)
    assert counts[0] == counts[1]
    return dict(
        start_epoch_s=start,
        end_epoch_s=end,
        overlap_start_epoch_s=overlap_start,
        overlap_end_epoch_s=overlap_end,
        overlap_fraction=overlap / elapsed,
        completed_calls_by_partition=counts,
        requested_bytes_total=sum(counts) * identity["nbytes"],
        gpu_duty_by_partition=duties,
        card_requested_tb_s=sum(counts) * identity["nbytes"] / elapsed / 1e12,
    )


def run_workers(
    worker_function,
    ids,
    groups,
    identities,
    group_key,
    directory,
    sampler,
    result,
    save,
    *,
    worker_args=(),
    idle_seconds=8,
):
    """Coordinate two private workers and count one socket power stream."""
    assert len(ids) == 2 and len(set(ids)) == 2
    assert groups and set(groups) == {p[group_key] for p in identities}
    assert len({json.dumps(p, sort_keys=True) for p in identities}) == len(identities)
    assert math.isfinite(idle_seconds) and idle_seconds >= 0
    ctx = mp.get_context("spawn")
    connections = []
    processes = []
    for rank, physical in enumerate(ids):
        parent, child = ctx.Pipe()
        process = ctx.Process(
            target=worker_function,
            args=(rank, physical, child, directory, *worker_args),
        )
        process.start()
        child.close()
        connections.append(parent)
        processes.append(process)
    try:
        with sampler:
            for group in groups:
                for rank, (conn, process) in enumerate(zip(connections, processes)):
                    assert receive(conn, process) == dict(
                        kind="ready", rank=rank, **{group_key: group}
                    )
                start = time.time()
                time.sleep(idle_seconds)
                result["idle"].append(
                    dict(
                        **{group_key: group},
                        after=False,
                        start_epoch_s=start,
                        end_epoch_s=time.time(),
                    )
                )
                save()
                for identity in [p for p in identities if p[group_key] == group]:
                    for conn in connections:
                        conn.send(dict(kind="prepare", identity=identity))
                    probes = [
                        receive(conn, process, 60)
                        for conn, process in zip(connections, processes)
                    ]
                    assert all(
                        r["kind"] == "probe"
                        and r["identity"] == identity
                        and r["rank"] == i
                        for i, r in enumerate(probes)
                    )
                    assert all(
                        math.isfinite(r["median_us"]) and r["median_us"] > 0
                        for r in probes
                    )
                    inner = max(
                        1,
                        math.ceil(2e6 / (max(r["median_us"] for r in probes) * CALLS)),
                    )
                    target = time.time() + 0.1
                    for conn in connections:
                        conn.send(
                            dict(
                                kind="measure",
                                identity=identity,
                                inner=inner,
                                start_epoch_s=target,
                            )
                        )
                    rows = [
                        receive(conn, process, 60)
                        for conn, process in zip(connections, processes)
                    ]
                    assert all(
                        r["kind"] == "timing"
                        and r["rank"] == i
                        and r["identity"] == identity
                        for i, r in enumerate(rows)
                    )
                    geometry = pair_geometry(rows)
                    for conn in connections:
                        conn.send(dict(kind="check", identity=identity))
                    checks = [
                        receive(conn, process, 60)
                        for conn, process in zip(connections, processes)
                    ]
                    assert all(
                        r["kind"] == "checked"
                        and r["rank"] == i
                        and r["identity"] == identity
                        and r["output_gate"]["status"] == "pass"
                        and r["output_gate"]["exact"] is True
                        for i, r in enumerate(checks)
                    )
                    result["blocks"].append(
                        dict(**identity, workers=rows, checks=checks, pair=geometry)
                    )
                    save()
                    print(json.dumps(dict(**identity, **geometry)), flush=True)
                start = time.time()
                time.sleep(idle_seconds)
                result["idle"].append(
                    dict(
                        **{group_key: group},
                        after=True,
                        start_epoch_s=start,
                        end_epoch_s=time.time(),
                    )
                )
                save()
                for conn in connections:
                    conn.send(dict(kind="release", **{group_key: group}))
            for rank, (conn, process) in enumerate(zip(connections, processes)):
                assert receive(conn, process) == dict(kind="complete", rank=rank)
                process.join(timeout=10)
                assert process.exitcode == 0
            result["workers"] = [
                json.loads((directory / f"worker{rank}.json").read_text())
                for rank in range(2)
            ]
        assert len(result["blocks"]) == len(identities)
        assert len(result["idle"]) == 2 * len(groups)
        result["completed"] = True
        save()
        print(
            json.dumps(
                dict(
                    completed=True,
                    diagnostic_only=True,
                    nomination_allowed=False,
                    active_partitions=2,
                )
            ),
            flush=True,
        )
    except BaseException as error:
        result["error"] = dict(type=type(error).__name__, message=str(error))
        save()
        raise
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        for conn in connections:
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--power-jsonl", type=Path)
    args = parser.parse_args()
    mix.validate_cpu()
    if args.cpu_check:
        assert len(phase_schedule()) == 24
        for value in ("0,1", "2,3", "4,5", "6,7"):
            selector(value)
        for value in ("0", "0,0", "1,2", "0,2", "0,1,2", "a,b", "1,0"):
            try:
                selector(value)
            except ValueError:
                pass
            else:
                raise AssertionError(value)
        print(
            json.dumps(
                dict(
                    brief="v1",
                    amendment=1,
                    cpu_protocol="pass",
                    phases=24,
                    gpu_executed=False,
                )
            )
        )
        return
    if args.json is None or args.power_jsonl is None:
        parser.error("Require --json and --power-jsonl")
    ids = selector(os.environ["HIP_VISIBLE_DEVICES"])
    # lane.py labels a single ngpu=2 cmd job TWIN_BUSY=0; that is not a GPU-idle claim.
    assert os.environ["TWIN_BUSY"] == "0", "Require one exclusive ngpu=2 lane job"
    root = Path(__file__).resolve().parents[1]
    assert (
        hashlib.sha256((root / "ow_bench/hbm_read_mix.py").read_bytes()).hexdigest()
        == HELPER_SHA
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    directory = args.json.parent / (args.json.stem + "_workers")
    directory.mkdir(exist_ok=False)
    result = dict(
        brief="v1",
        amendment=1,
        kind="hbm_read_pair",
        baseline_aiter=BASELINE,
        aiter_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_sha256=HELPER_SHA,
        sampler_sha256=hashlib.sha256(
            (root / "ow_bench/power_sample.py").read_bytes()
        ).hexdigest(),
        triton=mix.triton.__version__,
        hip=mix.torch.version.hip,
        hip_visible_devices=",".join(ids),
        runner_twin_busy=0,
        active_partitions=2,
        power_physical_hip=ids[0],
        power_streams=1,
        same_card_basis="Controller lane.py maps (2*k,2*k+1) to one physical card",
        completed=False,
        diagnostic_only=True,
        nomination_allowed=False,
        blocks=[],
        idle=[],
        workers=[],
    )

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    # Construct one read-only sampler for the first partition; workers keep the pair selector.
    original = os.environ["HIP_VISIBLE_DEVICES"]
    os.environ["HIP_VISIBLE_DEVICES"] = ids[0]
    try:
        sampler = PowerSampler(args.power_jsonl)
    finally:
        os.environ["HIP_VISIBLE_DEVICES"] = original
    run_workers(
        worker, ids, SIZES, phase_schedule(), "nbytes", directory, sampler, result, save
    )


if __name__ == "__main__":
    main()
