# SPDX-License-Identifier: MIT
# opt_weekend BRIEF.md v1 + Amendment 1
"""Timestamp read-only amd-smi samples for long benchmark phase analysis."""

import json
import os
from pathlib import Path
import subprocess
import threading
import time


class PowerSampler:
    """Sample the controller-selected exclusive partition without changing clocks."""

    def __init__(self, path):
        self.path = Path(path)
        self.gpu = os.environ.get("HIP_VISIBLE_DEVICES", "")
        if not self.gpu.isdigit():
            raise ValueError(
                "Power sampling requires the controller single-partition selector"
            )
        self.stop = threading.Event()
        self.valid = 0
        self.error = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x")
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        try:
            while not self.stop.is_set():
                record = dict(brief="v1 + Amendment 1", start_epoch_s=time.time())
                try:
                    result = subprocess.run(
                        ["amd-smi", "metric", "-g", self.gpu, "-p", "-c", "--json"],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=4,
                    )
                    record.update(out=json.loads(result.stdout), status="pass")
                    self.valid += 1
                except (subprocess.SubprocessError, ValueError, OSError) as error:
                    record.update(status="fail", error=str(error)[:500])
                record["end_epoch_s"] = time.time()
                self.stream.write(json.dumps(record) + "\n")
                self.stream.flush()
                self.stop.wait(0.75)
        except Exception as error:
            self.error = error

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError(
                "Power sampler did not stop after its bounded subprocess timeout"
            )
        self.stream.close()
        if exc_type is None:
            if self.error is not None:
                raise RuntimeError("Power sampler failed") from self.error
            if self.valid == 0:
                raise RuntimeError("No valid amd-smi power sample; inspect power JSONL")
