# SPDX-License-Identifier: MIT
# BRIEF v1 + Amendment1
"""Private unit owner: disable and quiesce before writable V escapes."""

from contextlib import contextmanager
import threading


class OwnershipError(RuntimeError):
    """The private unit cannot make the requested handoff safe."""


class DeviceVOwner:
    """Serialize trusted submissions and permanently revoke before alias return.

    The runtime owns V, its certificate and one stable device flag. This is
    a unit primitive, not SGLang's public-alias migration or startup gate.
    """

    def __init__(self, runtime):
        self._runtime = runtime
        self._lock = threading.RLock()
        self._state = "disabled"
        self._export_ready = False
        self._signature = runtime.signature()
        self._submission_depth = 0
        self._capture_depth = 0
        runtime.write_enable(0)
        runtime.synchronize()

    @property
    def state(self):
        with self._lock:
            return self._state

    def _check_backing(self):
        if self._runtime.signature() != self._signature:
            self._state = "revoked"
            self._export_ready = False
            if self._capture_depth or self._runtime.is_capturing():
                raise OwnershipError(
                    "Backing changed during capture; no alias is returned"
                )
            self._runtime.write_enable(0)
            self._runtime.synchronize()
            raise OwnershipError("Backing or layout changed; owner cannot be reused")

    def arm_private_fixture(self):
        """Arm once after the runtime verifies private fixture publication."""
        with self._lock:
            if (
                self._state != "disabled"
                or self._submission_depth
                or self._runtime.is_capturing()
            ):
                raise OwnershipError("Owner cannot be armed again or during capture")
            self._check_backing()
            self._runtime.verify_private_publication()
            self._runtime.synchronize()
            try:
                self._runtime.write_enable(1)
                self._runtime.synchronize()
            except BaseException:
                self._state = "revoked"
                self._export_ready = False
                raise
            self._state = "armed"

    @contextmanager
    def trusted_submission(self, capture=False):
        """Hold the host lock until one audited enqueue/capture operation returns."""
        with self._lock:
            self._check_backing()
            if self._state == "revoked" and not self._export_ready:
                raise OwnershipError("Revocation has not completed")
            self._submission_depth += 1
            self._capture_depth += int(capture)
            try:
                yield self._runtime.trusted_buffers()
            finally:
                self._capture_depth -= int(capture)
                self._submission_depth -= 1

    def export(self):
        """Return writable V only after disable completion and device quiescence."""
        with self._lock:
            if self._capture_depth or self._runtime.is_capturing():
                raise OwnershipError("Cannot return an alias during graph capture")
            if self._submission_depth:
                raise OwnershipError("Cannot export from a trusted submit callback")
            self._check_backing()
            if not self._export_ready:
                # Mark irreversible before the first operation that can fail.
                self._state = "revoked"
                self._runtime.write_enable(0)
                self._runtime.synchronize()
                self._export_ready = True
            return self._runtime.value_alias()
