"""BRIEF.md v1 + Amendment1: synthetic CPU IPC/barrier and cleanup proof.

No CUDA calls or measured timing/energy are represented by this test.
"""

import contextlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import tempfile

from ow_bench.hbm_read_pair import CALLS, run_workers


def cpu_worker(rank, physical, conn, directory, groups, identities, key, fault):
    try:
        for group in groups:
            conn.send(dict(kind="ready", rank=rank, **{key: group}))
            for index, identity in enumerate(p for p in identities if p[key] == group):
                assert conn.recv() == dict(kind="prepare", identity=identity)
                conn.send(
                    dict(
                        kind="probe",
                        rank=rank,
                        identity=identity,
                        median_us=-1 if fault == "probe" and rank == 1 else 250000,
                    )
                )
                command = conn.recv()
                assert command["kind"] == "measure" and command["identity"] == identity
                count = command["inner"] * CALLS * 6
                elapsed = count * 0.25
                start = command["start_epoch_s"] + rank * 0.001
                timing = dict(
                    start_epoch_s=start,
                    end_epoch_s=start + elapsed,
                    repeats=6,
                    graph_calls=CALLS,
                    inner=command["inner"],
                    samples_us=[250000] * 6,
                    median_us=250000,
                    total_calls=count,
                    event_ms=elapsed * 1000,
                )
                (directory / f"timing-{group}-{index}-{rank}").write_text("synthetic")
                conn.send(
                    dict(
                        kind="timing",
                        rank=1 - rank if fault == "rank" else rank,
                        identity=identity,
                        timing=timing,
                        audit={},
                    )
                )
                assert conn.recv() == dict(kind="check", identity=identity)
                # Parent must wait for both completion records before checking.
                assert all(
                    (directory / f"timing-{group}-{index}-{i}").exists() for i in (0, 1)
                )
                gate = dict(
                    status="fail" if fault == "gate" and rank == 1 else "pass",
                    exact=True,
                )
                conn.send(
                    dict(kind="checked", rank=rank, identity=identity, output_gate=gate)
                )
            assert conn.recv() == dict(kind="release", **{key: group})
        (directory / f"worker{rank}.json").write_text(
            json.dumps(dict(rank=rank, hip=physical, synthetic=True))
        )
        conn.send(dict(kind="complete", rank=rank))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        conn.close()


class CpuSampler:
    def __init__(self):
        self.entered = self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *args):
        self.exited += 1


def check(key, fault=None):
    groups = (1, 2) if key == "nbytes" else ("bf16", "fp8-shift4")
    identities = [
        (
            dict(**{key: g}, nbytes=1024, phase=p)
            if key != "nbytes"
            else dict(nbytes=g, phase=p)
        )
        for g in groups
        for p in ("before", "candidate", "after")
    ]
    result = dict(blocks=[], idle=[], workers=[], completed=False)
    sampler = CpuSampler()
    with tempfile.TemporaryDirectory(prefix="codexa-pair-protocol-") as tmp:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run_workers(
                    cpu_worker,
                    ["0", "1"],
                    groups,
                    identities,
                    key,
                    Path(tmp),
                    sampler,
                    result,
                    lambda: None,
                    worker_args=(groups, identities, key, fault),
                    idle_seconds=0,
                )
        except AssertionError:
            assert fault and result["completed"] is False and "error" in result
        else:
            assert fault is None and result["completed"] is True
            assert len(result["blocks"]) == 6 and len(result["idle"]) == 4
            assert len(result["workers"]) == 2 and all(
                r["synthetic"] for r in result["workers"]
            )
    assert sampler.entered == sampler.exited == 1
    assert (
        not mp.active_children()
    ), "Failed protocol must not leave child processes alive"


def main():
    for key in ("nbytes", "format"):
        check(key)
        for fault in ("probe", "rank", "gate"):
            check(key, fault)
    print(
        json.dumps(
            dict(
                brief="v1",
                amendment=1,
                status="pass",
                successful_group_protocols=2,
                failed_protocols_rejected=6,
                cleanup=True,
                barriers=True,
                synthetic=True,
                gpu_executed=False,
            )
        )
    )


if __name__ == "__main__":
    main()
