"""BRIEF v1 + Amendment1: CPU regression for native artifact bundle identity."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).with_name("attention_zero_v_prefetch_unit.py")
tree = ast.parse(SOURCE.read_text())
function = next(
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name == "native_record"
)
namespace = dict(hashlib=hashlib, json=json, os=os, Path=Path, re=re)
# Execute the actual committed collector without importing GPU fixture setup.
exec(
    compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"),
    namespace,
)
native_record = namespace["native_record"]


def compiled():
    return SimpleNamespace(
        name="artifact_regression",
        metadata=SimpleNamespace(num_warps=1, num_stages=3, shared=8192),
        asm={
            "ttir": "first ttir\n",
            "ttgir": "first ttgir\n",
            "llir": "first llir\n",
            "amdgcn": ".vgpr_count: 380\n.amdhsa_private_segment_fixed_size 0\n",
        },
    )


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="codexA_req36r1_artifacts_")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        environment = patch.dict(os.environ, CODEXA_REQ36_OUT=directory.name)
        environment.start()
        self.addCleanup(environment.stop)

    def verify(self, row):
        suffix_hashes = {}
        for name, digest in row["artifacts"].items():
            self.assertEqual(Path(name).name, name)
            suffix = name.rsplit(".", 1)[1]
            suffix_hashes[suffix] = digest
            self.assertEqual(
                hashlib.sha256((self.root / "native" / name).read_bytes()).hexdigest(),
                digest,
            )
            self.assertEqual(name, f'{row["role"]}_{row["bundle_sha256"]}.{suffix}')
        self.assertEqual(row["assembly_sha256"], suffix_hashes["amdgcn"])
        self.assertEqual(
            row["bundle_sha256"],
            hashlib.sha256(
                json.dumps(
                    suffix_hashes, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest(),
        )

    def test_identical_isa_different_ir_coexist_without_overwrite(self):
        for role in ("candidate", "stock-producer", "stock-reduce"):
            first = compiled()
            before = native_record(first, role)
            self.verify(before)
            saved = {
                name: (self.root / "native" / name).read_bytes()
                for name in before["artifacts"]
            }
            for suffix in ("ttir", "ttgir", "llir"):
                second = compiled()
                second.asm[suffix] = f"different {suffix}\n"
                after = native_record(second, role)
                self.verify(after)
                self.assertEqual(before["assembly_sha256"], after["assembly_sha256"])
                self.assertNotEqual(before["bundle_sha256"], after["bundle_sha256"])
                self.assertTrue(set(before["artifacts"]).isdisjoint(after["artifacts"]))
                for name, payload in saved.items():
                    self.assertEqual(
                        (self.root / "native" / name).read_bytes(), payload
                    )

    def test_identical_bundle_deduplicates(self):
        first = native_record(compiled(), "candidate")
        before = sorted((self.root / "native").iterdir())
        self.assertEqual(first, native_record(compiled(), "candidate"))
        self.assertEqual(before, sorted((self.root / "native").iterdir()))
        self.verify(first)

    def test_dictionary_order_does_not_change_bundle(self):
        first = compiled()
        second = compiled()
        second.asm = dict(reversed(tuple(second.asm.items())))
        self.assertEqual(
            native_record(first, "candidate"), native_record(second, "candidate")
        )

    def test_optional_ttir_has_distinct_identity(self):
        first = native_record(compiled(), "stock-reduce")
        second = compiled()
        del second.asm["ttir"]
        after = native_record(second, "stock-reduce")
        self.verify(after)
        self.assertEqual(first["assembly_sha256"], after["assembly_sha256"])
        self.assertNotEqual(first["bundle_sha256"], after["bundle_sha256"])
        self.assertFalse(any(name.endswith(".ttir") for name in after["artifacts"]))

    def test_corrupted_existing_payload_is_rejected(self):
        row = native_record(compiled(), "candidate")
        for name in row["artifacts"]:
            path = self.root / "native" / name
            original = path.read_bytes()
            path.write_text("corrupted payload\n")
            with self.assertRaises(AssertionError):
                native_record(compiled(), "candidate")
            self.assertEqual(path.read_text(), "corrupted payload\n")
            path.write_bytes(original)

    def test_required_payloads_still_required(self):
        for suffix in ("ttgir", "llir"):
            value = compiled()
            del value.asm[suffix]
            with self.assertRaises(AssertionError):
                native_record(value, "candidate")

    def test_roles_keep_independent_paths(self):
        rows = [
            native_record(compiled(), role)
            for role in ("candidate", "stock-producer", "stock-reduce")
        ]
        self.assertEqual(len({row["bundle_sha256"] for row in rows}), 1)
        self.assertEqual(len({name for row in rows for name in row["artifacts"]}), 12)
        for row in rows:
            self.verify(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ArtifactTests)
    )
    record = dict(
        brief="v1 + Amendment1",
        completed=result.wasSuccessful(),
        tests=result.testsRun,
        failures=len(result.failures),
        errors=len(result.errors),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        executed_function="native_record",
        diagnostic_only=True,
        nomination_allowed=False,
    )
    if arguments.out:
        with arguments.out.open("x") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
