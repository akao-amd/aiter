"""BRIEF v1 + Amendment1: actual unit-owner CPU ordering/failure tests."""

import argparse
import hashlib
import json
from pathlib import Path
import threading
import unittest

from attention_v_device_owner import DeviceVOwner, OwnershipError


class FakeRuntime:
    def __init__(self):
        self.log = []
        self.enable = None
        self.backing = "owned-backing"
        self.value = object()
        self.capturing = False
        self.failure = None
        self.pending = []

    def signature(self):
        return self.backing

    def write_enable(self, value):
        self.log.append(("write", value))
        if self.failure == "write":
            raise RuntimeError("injected write failure")
        self.pending.append(value)

    def synchronize(self):
        self.log.append(("sync",))
        if self.failure == "sync":
            raise RuntimeError("injected synchronize failure")
        if self.pending:
            self.enable = self.pending[-1]
        self.pending.clear()

    def verify_private_publication(self):
        self.log.append(("publication",))
        if self.failure == "publication":
            raise RuntimeError("injected publication failure")

    def trusted_buffers(self):
        return self.value, "words", "stable-device-enable-address"

    def value_alias(self):
        if self.enable != 0 or self.pending:
            raise AssertionError("Alias before completed disable")
        self.log.append(("alias",))
        return self.value

    def is_capturing(self):
        return self.capturing


class OwnerTests(unittest.TestCase):
    def owner(self, arm=True):
        runtime = FakeRuntime()
        owner = DeviceVOwner(runtime)
        self.assertEqual(runtime.enable, 0)
        if arm:
            owner.arm_private_fixture()
            self.assertEqual(runtime.enable, 1)
        return owner, runtime

    def test_disabled_initialization_and_single_arm(self):
        owner, runtime = self.owner(False)
        self.assertEqual(owner.state, "disabled")
        owner.arm_private_fixture()
        self.assertEqual(owner.state, "armed")
        with self.assertRaises(OwnershipError):
            owner.arm_private_fixture()
        self.assertEqual(runtime.enable, 1)

    def test_permanent_revoke_before_alias(self):
        owner, runtime = self.owner()
        runtime.log.clear()
        self.assertIs(owner.export(), runtime.value)
        self.assertEqual(runtime.log, [("write", 0), ("sync",), ("alias",)])
        self.assertEqual(owner.state, "revoked")
        with self.assertRaises(OwnershipError):
            owner.arm_private_fixture()
        self.assertIs(owner.export(), runtime.value)
        with owner.trusted_submission() as buffers:
            self.assertIs(buffers[0], runtime.value)
        self.assertEqual(runtime.enable, 0)

    def test_capture_rejection_returns_no_alias_or_disable(self):
        for runtime_capture in (False, True):
            owner, runtime = self.owner()
            runtime.log.clear()
            if runtime_capture:
                runtime.capturing = True
                with self.assertRaises(OwnershipError):
                    owner.export()
            else:
                with owner.trusted_submission(capture=True):
                    with self.assertRaises(OwnershipError):
                        owner.export()
            self.assertEqual(runtime.log, [])
            self.assertEqual(owner.state, "armed")

    def test_reentrant_export_from_submitter_is_rejected(self):
        owner, runtime = self.owner()
        with owner.trusted_submission():
            with self.assertRaises(OwnershipError):
                owner.export()
        self.assertEqual(runtime.enable, 1)

    def test_submit_exception_releases_lock(self):
        owner, runtime = self.owner()
        with self.assertRaises(RuntimeError):
            with owner.trusted_submission():
                raise RuntimeError("submit callback failed")
        owner.export()
        self.assertEqual(runtime.enable, 0)

    def test_write_or_sync_failure_never_returns_alias(self):
        for failed in ("write", "sync"):
            owner, runtime = self.owner()
            runtime.log.clear()
            runtime.failure = failed
            with self.assertRaises(RuntimeError):
                owner.export()
            self.assertEqual(owner.state, "revoked")
            self.assertNotIn(("alias",), runtime.log)
            with self.assertRaises(OwnershipError):
                owner.arm_private_fixture()
            with self.assertRaises(OwnershipError):
                with owner.trusted_submission():
                    pass
            runtime.failure = None
            self.assertIs(owner.export(), runtime.value)
            self.assertEqual(runtime.enable, 0)

    def test_arm_write_or_sync_failure_is_permanently_revoked(self):
        for failed in ("write", "sync"):
            owner, runtime = self.owner(False)
            runtime.failure = failed
            with self.assertRaises(RuntimeError):
                owner.arm_private_fixture()
            # A sync failure before the enable attempt leaves the unit disabled.
            if failed == "write":
                self.assertEqual(owner.state, "revoked")
            runtime.failure = None
            self.assertIs(owner.export(), runtime.value)

    def test_publication_failure_stays_disabled(self):
        owner, runtime = self.owner(False)
        runtime.failure = "publication"
        with self.assertRaises(RuntimeError):
            owner.arm_private_fixture()
        self.assertEqual(owner.state, "disabled")
        self.assertEqual(runtime.enable, 0)

    def test_arm_during_external_capture_or_submission_is_rejected(self):
        for external in (False, True):
            owner, runtime = self.owner(False)
            if external:
                runtime.capturing = True
                with self.assertRaises(OwnershipError):
                    owner.arm_private_fixture()
            else:
                with owner.trusted_submission():
                    with self.assertRaises(OwnershipError):
                        owner.arm_private_fixture()
            self.assertEqual(runtime.enable, 0)
            self.assertEqual(owner.state, "disabled")

    def test_backing_change_during_capture_cannot_enqueue_sync_or_alias(self):
        owner, runtime = self.owner()
        runtime.capturing = True
        runtime.backing = "changed-backing"
        runtime.log.clear()
        with self.assertRaises(OwnershipError):
            with owner.trusted_submission():
                pass
        self.assertEqual(owner.state, "revoked")
        self.assertEqual(runtime.log, [])
        runtime.capturing = False
        with self.assertRaises(OwnershipError):
            owner.export()
        self.assertEqual(runtime.enable, 0)
        self.assertNotIn(("alias",), runtime.log)

    def test_layout_or_storage_change_never_returns_new_alias(self):
        for operation in ("export", "submit", "arm"):
            owner, runtime = self.owner(operation != "arm")
            runtime.backing = "changed-layout-or-storage"
            with self.assertRaises(OwnershipError):
                if operation == "submit":
                    with owner.trusted_submission():
                        pass
                else:
                    getattr(
                        owner,
                        "export" if operation == "export" else "arm_private_fixture",
                    )()
            self.assertEqual(owner.state, "revoked")
            self.assertEqual(runtime.enable, 0)
            self.assertNotIn(("alias",), runtime.log)

    def test_threaded_submit_and_export_serialize(self):
        owner, runtime = self.owner()
        entered, exporter_started, submit_done = (threading.Event() for _ in range(3))
        errors = []

        def submit():
            try:
                with owner.trusted_submission():
                    entered.set()
                    self.assertTrue(exporter_started.wait(5))
                    self.assertEqual(runtime.enable, 1)
                    self.assertNotIn(("alias",), runtime.log)
                    runtime.log.append(("reader_enqueue",))
                submit_done.set()
            except BaseException as error:
                errors.append(error)

        def export():
            try:
                self.assertTrue(entered.wait(5))
                exporter_started.set()
                owner.export()
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=f) for f in (submit, export)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertFalse(errors, errors)
        self.assertTrue(submit_done.is_set())
        index = runtime.log.index(("reader_enqueue",))
        self.assertEqual(
            runtime.log[index + 1 :], [("write", 0), ("sync",), ("alias",)]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(OwnerTests)
    )
    record = dict(
        brief="v1 + Amendment1",
        completed=result.wasSuccessful(),
        tests=result.testsRun,
        failures=len(result.failures),
        errors=len(result.errors),
        GPU_executed=False,
        production_ownership_migration=False,
        nomination_allowed=False,
        owner_sha256=hashlib.sha256(
            Path(__file__).with_name("attention_v_device_owner.py").read_bytes()
        ).hexdigest(),
    )
    with args.out.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
