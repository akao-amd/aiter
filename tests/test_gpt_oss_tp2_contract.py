# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only contract checks. These do not validate a GPU kernel or its speed."""

import ast
import dataclasses
import importlib.util
import json
import math
import sys
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

_path = Path(__file__).resolve().parents[1] / "op_tests/mega_moe_tp2_contract.py"
_spec = importlib.util.spec_from_file_location("_gpt_oss_tp2_contract_cpu", _path)
oracle = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = oracle
_spec.loader.exec_module(oracle)
Recipe = oracle.load_recipe()

_resource_path = (
    Path(__file__).resolve().parents[1]
    / "aiter/ops/flydsl/kernels/mega_moe_tp_1250/resources.py"
)
_resource_spec = importlib.util.spec_from_file_location(
    "_gpt_oss_tp_resources_cpu", _resource_path
)
resources = importlib.util.module_from_spec(_resource_spec)
sys.modules[_resource_spec.name] = resources
_resource_spec.loader.exec_module(resources)


class _TensorMetadata:
    """Device tensor metadata whose contents are deliberately unavailable."""

    _next_pointer = 0x100000

    def __init__(self, shape, dtype, *, strides=None, pointer=None, device=None):
        self.shape, self.dtype = tuple(shape), dtype
        self.device = device or SimpleNamespace(type="cuda", index=0)
        self._strides = strides
        if pointer is None:
            pointer = self._next_pointer
            type(self)._next_pointer += max(16, self.numel() * self.element_size())
            type(self)._next_pointer = (type(self)._next_pointer + 15) // 16 * 16
        self._pointer = pointer

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return {"uint8": 1, "bf16": 2, "fp32": 4, "int32": 4}[self.dtype]

    def stride(self):
        if self._strides is not None:
            return self._strides
        strides, product = [], 1
        for size in reversed(self.shape):
            strides.insert(0, product)
            product *= size
        return tuple(strides)

    def is_contiguous(self):
        product = 1
        for size, stride in zip(reversed(self.shape), reversed(self.stride())):
            if size > 1 and stride != product:
                return False
            product *= size
        return True

    def data_ptr(self):
        return self._pointer

    def __getitem__(self, rows):
        if (
            not isinstance(rows, slice)
            or rows.start is not None
            or rows.step is not None
        ):
            raise AssertionError("only output prefix views are expected")
        return type(self)(
            (rows.stop, *self.shape[1:]),
            self.dtype,
            strides=self.stride(),
            pointer=self._pointer,
            device=self.device,
        )

    def item(self):
        raise AssertionError("forward attempted to read device contents")


class HostDispatchTests(unittest.TestCase):
    """Exercise host behavior without importing aiter's GPU-only package init."""

    def setUp(self):
        path = _resource_path.with_name("engine.py")
        names = {
            "_GptOssBucket",
            "_tensor_signature",
            "_require_tensor",
            "GptOssMegaMoEEngine",
        }
        # Execute the production host definitions, retaining their imports and
        # function bodies. Only the torch/pointer dispatch boundary is replaced.
        nodes = [
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
        ]
        future = ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        )
        module = ast.fix_missing_locations(
            ast.Module(body=[future, *nodes], type_ignores=[])
        )
        self.launches = []
        torch = SimpleNamespace(
            Tensor=_TensorMetadata,
            uint8="uint8",
            float32="fp32",
            bfloat16="bf16",
            int32="int32",
            cuda=SimpleNamespace(current_stream=lambda device: "capture-stream"),
        )
        self.ns = {
            "__name__": "_cpu_megamoe.engine",
            "__package__": "_cpu_megamoe",
            "torch": torch,
            "dataclasses": dataclasses,
            "ResidencyProof": resources.ResidencyProof,
            "ResourceRefusal": resources.ResourceRefusal,
            "ptr_arg": lambda tensor: tensor.data_ptr(),
            "_run_compiled": lambda launcher, *args, **kwargs: self.launches.append(
                (launcher, args)
            ),
        }
        host_module = ModuleType(self.ns["__name__"])
        host_module.__dict__.update(self.ns)
        self.ns = host_module.__dict__
        module_patch = patch.dict(sys.modules, {host_module.__name__: host_module})
        module_patch.start()
        self.addCleanup(module_patch.stop)
        exec(  # noqa: S102 - trusted production definitions
            compile(module, str(path), "exec"), self.ns
        )
        self.engine_type = self.ns["GptOssMegaMoEEngine"]

    def preparation_runtime(self):
        """Replace only runtime boundaries; execute the real preparation body."""
        tile_type = dataclasses.make_dataclass(
            "PreparationTile", [("m_warp", int), ("n_warp", int)], frozen=True
        )
        cfg_type = dataclasses.make_dataclass(
            "PreparationConfig",
            [
                (name, bool, dataclasses.field(default=value))
                for name, value in (
                    ("local_hist", True),
                    ("df0", True),
                    ("df1", True),
                    ("df2", True),
                    ("ovl", False),
                    ("b_first", False),
                )
            ]
            + [
                ("cta_per_cu", int, dataclasses.field(default=1)),
                (
                    "g1",
                    object,
                    dataclasses.field(default_factory=lambda: tile_type(1, 4)),
                ),
            ],
            frozen=True,
        )
        self.capture = False
        self.reported_units = 96
        self.allocations, self.compilations = [], []
        self.allocation_extra = {}
        self.unrelated_blocks = []
        self.snapshot_calls = 0
        self.refused_rows = set()
        self.compile_errors = {}
        self.preparation_launcher = SimpleNamespace(_cf_by_specialization={})

        def factory(*, bucket_rows, rank, n_cu, cfg):
            self.compilations.append(bucket_rows)
            if bucket_rows in self.refused_rows:
                raise resources.ResourceRefusal("injected occupancy refusal")
            if bucket_rows in self.compile_errors:
                raise self.compile_errors[bucket_rows]
            return self.preparation_launcher, n_cu * cfg.cta_per_cu

        def allocate(shape, *, dtype, device, fill=None):
            result = _TensorMetadata(shape, dtype, device=device)
            self.allocations.append(result)
            return result

        fake_torch = self.ns["torch"]
        fake_torch.full = lambda shape, fill, **kwargs: allocate(
            shape, fill=fill, **kwargs
        )
        fake_torch.empty = allocate
        fake_torch.cuda.device = lambda device: nullcontext()
        fake_torch.cuda.is_current_stream_capturing = lambda: self.capture
        fake_torch.cuda.get_device_properties = lambda device: SimpleNamespace(
            multi_processor_count=self.reported_units
        )

        def memory_snapshot():
            self.snapshot_calls += 1
            return [
                {
                    "device": tensor.device.index,
                    "address": tensor.data_ptr(),
                    "blocks": [
                        {
                            "size": (tensor.numel() * tensor.element_size() + 511)
                            // 512
                            * 512
                            + self.allocation_extra.get(index, 0),
                            "requested_size": tensor.numel() * tensor.element_size(),
                            "state": "active_allocated",
                        }
                    ],
                }
                for index, tensor in enumerate(self.allocations)
            ] + self.unrelated_blocks

        fake_torch.cuda.memory_snapshot = memory_snapshot
        compiled = SimpleNamespace(max_blocks_per_cu=lambda: 3)
        self.ns["_compiled_resources"] = lambda *args: resources.CompiledResources(
            "1" * 64, "gpt_oss_moe", 300, 80, 100 * 1024, 0, 32, 128
        )
        self.ns["_preload_compiled"] = lambda *args: compiled
        self.ns["os"] = SimpleNamespace(environ={})
        self.ns["fx"] = SimpleNamespace(Uint8="uint8", Stream=lambda value: value)
        compiler = SimpleNamespace(
            from_c_void_p=lambda dtype, value: value,
            compile=lambda *args: compiled,
        )
        modules = {
            "flydsl": SimpleNamespace(compiler=compiler),
            "flydsl.compiler": compiler,
            "aiter.jit.utils.chip_info": SimpleNamespace(
                get_gfx_runtime=lambda: "gfx1250",
                get_lds_capacity_bytes=lambda arch: 320 * 1024,
            ),
            "_cpu_megamoe.config": SimpleNamespace(
                gpt_oss_launch_cfg=cfg_type,
                gpt_oss_scratch_shapes=lambda rows, cfg: {
                    "out": (rows, 2880),
                    **{name: (rows,) for name in self.engine_type._SCRATCH_NAMES},
                },
            ),
            "_cpu_megamoe.kernel": SimpleNamespace(compile_gpt_oss_mega_moe=factory),
            "_cpu_megamoe.device": SimpleNamespace(_EXP={"nofence"}),
        }
        return patch.dict(sys.modules, modules)

    def preparation_engine(self, buckets=(8, 168)):
        engine = self.engine(buckets)
        for scale in engine.weights[-2:]:
            scale.item = lambda: 1.0
        return engine

    def engine(self, buckets=(168,)):
        shapes = {
            "w13": ((128, 3072, 1536), "uint8"),
            "w13_scale": ((128, 3072, 96), "uint8"),
            "w13_bias": ((128, 3072), "fp32"),
            "w2": ((128, 3072, 768), "uint8"),
            "w2_scale": ((128, 3072, 48), "uint8"),
            "w2_bias": ((128, 3072), "fp32"),
            "a13_scale": ((1,), "fp32"),
            "a2_scale": ((1,), "fp32"),
        }
        device = SimpleNamespace(type="cuda", index=0)
        weights = {
            name: _TensorMetadata(shape, dtype, device=device)
            for name, (shape, dtype) in shapes.items()
        }
        return self.engine_type(**weights, rank=0, row_buckets=buckets)

    def admit(self, engine, rows, launcher=None):
        scratch = {
            name: _TensorMetadata((1,), "int32", device=engine.device)
            for name in engine._SCRATCH_NAMES
        }
        signature = tuple(
            self.ns["_tensor_signature"](tensor) for tensor in engine.weights
        )
        compiled = object()
        launcher = launcher or SimpleNamespace(_cf_by_specialization={})
        key = engine._specialization_key(rows, None, signature)
        launcher._cf_by_specialization[key] = compiled
        engine._prepared[rows] = self.ns["_GptOssBucket"](
            rows,
            None,
            scratch,
            _TensorMetadata((rows, 2880), "bf16", device=engine.device),
            launcher,
            compiled,
            None,
            signature,
            key,
        )

    def operands(self, engine, rows=168, **changes):
        values = {
            "x": _TensorMetadata((rows, 2880), "bf16", device=engine.device),
            "topk_weights": _TensorMetadata((rows, 4), "fp32", device=engine.device),
            "topk_ids": _TensorMetadata((rows, 4), "int32", device=engine.device),
            "valid_rows": _TensorMetadata((1,), "int32", device=engine.device),
        }
        return {**values, **changes}

    def test_unprepared_bucket_refuses_before_dispatch(self):
        engine = self.engine()
        self.assertFalse(engine.supports(168))
        with self.assertRaisesRegex(ValueError, "not prepared"):
            engine.forward(**self.operands(engine))
        self.assertEqual(self.launches, [])

    def test_empty_live_rows_are_device_owned_and_still_dispatch_full_abi(self):
        engine = self.engine()
        self.admit(engine, 168)
        operands = self.operands(engine)
        result = engine.forward(**operands)
        self.assertIs(result, engine._prepared[168].out)
        args = self.launches[-1][1]
        self.assertEqual(len(args), 25)
        self.assertEqual(args[10], operands["topk_weights"].data_ptr())
        self.assertEqual(args[11], operands["valid_rows"].data_ptr())
        self.assertEqual(args[-1], "capture-stream")

    def test_alternating_buckets_preserves_each_scratch_and_counter_bundle(self):
        engine = self.engine((8, 168))
        for rows in (8, 168):
            self.admit(engine, rows)
        for rows in (168, 8, 168, 8):
            engine.forward(**self.operands(engine, rows))
            self.assertEqual(
                self.launches[-1][1][21],
                engine._prepared[rows].scratch["ctrl"].data_ptr(),
            )
        self.assertNotEqual(
            engine._prepared[8].scratch["ctrl"].data_ptr(),
            engine._prepared[168].scratch["ctrl"].data_ptr(),
        )

    def test_padded_output_view_is_rejected_without_copy_or_launch(self):
        engine = self.engine()
        self.admit(engine, 168)
        padded = _TensorMetadata(
            (168, 2880), "bf16", strides=(3072, 1), device=engine.device
        )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            engine.forward(**self.operands(engine), out=padded)
        self.assertEqual(self.launches, [])

    def test_rebound_weight_pointer_is_rejected_before_cached_dispatch(self):
        engine = self.engine()
        self.admit(engine, 168)
        engine.weights[0]._pointer += 16
        with self.assertRaisesRegex(ValueError, "storage after preparation"):
            engine.forward(**self.operands(engine))
        self.assertEqual(self.launches, [])

    def test_launch_exception_marks_engine_unusable_instead_of_fallback(self):
        engine = self.engine()
        self.admit(engine, 168)

        def fail(*args, **kwargs):
            raise RuntimeError("launch failure")

        self.ns["_run_compiled"] = fail
        with self.assertRaisesRegex(RuntimeError, "launch failure"):
            engine.forward(**self.operands(engine))
        with self.assertRaisesRegex(RuntimeError, "unusable"):
            engine.supports(168)

    def test_replaced_cached_handle_cannot_bypass_resource_admission(self):
        engine = self.engine()
        self.admit(engine, 168)
        bucket = engine._prepared[168]
        bucket.launcher._cf_by_specialization[bucket.specialization_key] = object()
        with self.assertRaisesRegex(RuntimeError, "unaudited specialization"):
            engine.forward(**self.operands(engine))
        self.assertEqual(self.launches, [])

    def test_partial_output_input_overlap_is_rejected_before_dispatch(self):
        engine = self.engine()
        self.admit(engine, 168)
        operands = self.operands(engine)
        out = _TensorMetadata(
            (168, 2880),
            "bf16",
            pointer=operands["x"].data_ptr() + 16,
            device=engine.device,
        )
        with self.assertRaisesRegex(ValueError, "overlap"):
            engine.forward(**operands, out=out)
        self.assertEqual(self.launches, [])

    def test_preparing_another_layer_preserves_the_first_layers_admitted_handle(self):
        first, second = self.engine(), self.engine()
        shared_launcher = SimpleNamespace(_cf_by_specialization={})
        self.admit(first, 168, shared_launcher)
        self.admit(second, 168, shared_launcher)
        first.forward(**self.operands(first))
        second.forward(**self.operands(second))
        first.forward(**self.operands(first))
        self.assertEqual(len(self.launches), 3)
        self.assertNotEqual(
            first._prepared[168].specialization_key,
            second._prepared[168].specialization_key,
        )

    def test_workspace_charges_rounded_scratch_and_one_default_output(self):
        with self.preparation_runtime():
            engine = self.preparation_engine()
            self.assertTrue(engine.prepare())
            self.assertEqual(engine.workspace_manifest(), {8: 5632, 168: 976384})
            self.assertEqual(self.snapshot_calls, 1)
            self.capture = True
            # The declaration is frozen before capture and needs no new audit.
            self.assertEqual(engine.workspace_manifest(), {8: 5632, 168: 976384})
            self.assertEqual(self.snapshot_calls, 1)

    def test_workspace_counts_oversized_scratch_blocks_but_excludes_unknown_allocations(
        self,
    ):
        with self.preparation_runtime():
            engine = self.preparation_engine((16, 168))
            output = _TensorMetadata((168, 2880), "bf16", device=engine.device)
            # Native admission assigned bucket 168's A2 an oversized cached
            # block; no other known scratch buffer accounted for the 384 KiB.
            self.allocation_extra = {13: 384 * 1024}
            self.unrelated_blocks = [
                {
                    "device": 0,
                    "address": output.data_ptr(),
                    "blocks": [{"size": 1 << 20, "state": "active_allocated"}],
                },
                {
                    "device": 0,
                    "address": 0x9999999999,
                    "blocks": [{"size": 1 << 30, "state": "active_allocated"}],
                },
            ]
            self.assertTrue(engine.prepare(output_buffer=output))
            self.assertEqual(
                engine.workspace_manifest(),
                {16: 5632, 168: 8704 + 384 * 1024},
            )

    def test_workspace_audit_refusal_does_not_advertise_ready_buckets(self):
        with self.preparation_runtime():
            engine = self.preparation_engine()
            self.ns["torch"].cuda.memory_snapshot = list
            self.assertFalse(engine.prepare())
            self.assertIn("workspace", engine.refusal_reasons)
            self.assertFalse(engine.supports(8))
            self.assertEqual(engine.workspace_manifest(), {})
            self.assertEqual(self.launches, [])

    def test_prepare_derives_grid_from_device_units_and_retained_occupancy(self):
        for units in (48, 120):
            with self.subTest(units=units), self.preparation_runtime():
                self.reported_units = units
                engine = self.preparation_engine((168,))
                self.assertTrue(engine.prepare())
                self.assertTrue(engine.supports(168))
                proof = engine.resource_manifest()[168]
                self.assertEqual(proof["reported_units"], units)
                self.assertEqual(proof["resident_grid"], units)
                self.assertEqual(self.launches, [])

    def test_prepare_reuses_caller_output_without_allocating_an_output_payload(self):
        with self.preparation_runtime():
            engine = self.preparation_engine()
            output = _TensorMetadata((168, 2880), "bf16", device=engine.device)
            self.assertTrue(engine.prepare(output_buffer=output))
            self.assertEqual(len(self.allocations), 2 * len(engine._SCRATCH_NAMES))
            for rows, bucket in engine._prepared.items():
                self.assertIs(bucket.output_storage, output)
                self.assertEqual(bucket.out.shape, (rows, 2880))
                self.assertEqual(bucket.out.data_ptr(), output.data_ptr())
                self.assertTrue(engine.supports(rows))
            self.assertFalse(engine._owns_output)

    def test_prepare_allocates_one_max_row_output_and_is_idempotent(self):
        with self.preparation_runtime():
            engine = self.preparation_engine()
            self.assertTrue(engine.prepare())
            outputs = [tensor for tensor in self.allocations if len(tensor.shape) == 2]
            self.assertEqual(len(outputs), 1)
            self.assertEqual(outputs[0].shape, (168, 2880))
            self.assertTrue(engine._owns_output)
            allocations = len(self.allocations)
            self.assertTrue(engine.prepare())
            self.assertEqual(len(self.allocations), allocations)
            self.assertEqual(self.compilations, [8, 168])
            with self.assertRaisesRegex(ValueError, "cannot change"):
                engine.prepare(
                    output_buffer=_TensorMetadata(
                        (168, 2880), "bf16", device=engine.device
                    )
                )

    def test_prepare_refusal_never_advertises_partially_prepared_buckets(self):
        with self.preparation_runtime():
            engine = self.preparation_engine()
            self.refused_rows.add(168)
            self.assertFalse(engine.prepare())
            self.assertEqual(set(engine.refusal_reasons), {168})
            self.assertFalse(engine.supports(8))
            self.assertFalse(engine.supports(168))
            self.assertIsNone(engine._output_buffer)
            self.assertEqual(self.launches, [])
            self.refused_rows.clear()
            self.assertTrue(engine.prepare())
            self.assertEqual(engine.refusal_reasons, {})

    def test_prepare_cannot_compile_or_allocate_during_graph_capture(self):
        with self.preparation_runtime():
            engine = self.preparation_engine()
            self.capture = True
            with self.assertRaisesRegex(RuntimeError, "before graph capture"):
                engine.prepare()
            self.assertEqual(self.compilations, [])
            self.assertEqual(self.allocations, [])

    def test_compiler_type_error_is_an_admission_refusal_before_allocation(self):
        with self.preparation_runtime():
            engine = self.preparation_engine((168,))
            self.compile_errors[168] = TypeError("unsupported compiler operand")
            self.assertFalse(engine.prepare())
            self.assertIn(
                "TypeError: unsupported compiler operand", engine.refusal_reasons[168]
            )
            self.assertFalse(engine.supports(168))
            self.assertEqual(self.allocations, [])
            self.assertEqual(self.launches, [])


class PersistentAdmissionTests(unittest.TestCase):
    """The numerical oracle cannot reach code-object/occupancy admission failures."""

    def compiled(self, **changes):
        values = {
            "code_sha256": "1" * 64,
            "kernel_name": "gpt_oss_moe",
            "vgprs": 300,
            "sgprs": 80,
            "lds_bytes": 100 * 1024,
            "private_bytes": 0,
            "wave_size": 32,
            "block_threads": 128,
        }
        return resources.CompiledResources(**{**values, **changes})

    def proof(self, compiled=None, **changes):
        values = {
            "resources": compiled or self.compiled(),
            "device_index": 0,
            "reported_units": 96,
            "lds_bytes_per_unit": 320 * 1024,
            "blocks_per_unit": 3,
            "cta_per_unit": 3,
        }
        return resources.ResidencyProof(**{**values, **changes})

    def test_driver_occupancy_can_refuse_an_arithmetically_fitting_kernel(self):
        with self.assertRaisesRegex(resources.ResourceRefusal, "HIP occupancy"):
            self.proof(blocks_per_unit=2)
        # An identical binary can safely use the smaller grid; the larger
        # grid must never be launched and checked for a timeout after the fact.
        self.assertEqual(
            self.proof(blocks_per_unit=2, cta_per_unit=2).resident_grid, 192
        )

    def test_partition_unit_count_does_not_replace_occupancy_admission(self):
        for units in (48, 120):
            with self.subTest(units=units):
                self.assertEqual(
                    self.proof(reported_units=units).resident_grid, units * 3
                )
                with self.assertRaisesRegex(resources.ResourceRefusal, "HIP occupancy"):
                    self.proof(reported_units=units, blocks_per_unit=2)

    def test_actual_register_and_rounded_lds_usage_refuse_overcommitted_grid(self):
        with self.assertRaisesRegex(resources.ResourceRefusal, "VGPR"):
            self.proof(self.compiled(vgprs=342))
        with self.assertRaisesRegex(resources.ResourceRefusal, "LDS"):
            self.proof(self.compiled(lds_bytes=109226))
        with self.assertRaisesRegex(resources.ResourceRefusal, "LDS"):
            self.proof(self.compiled(dynamic_lds_bytes=9 * 1024))

    def test_old_proof_cannot_admit_changed_code_device_or_block_geometry(self):
        original = self.compiled()
        proof = self.proof(original)
        proof.validate_for(original, 0, 3)
        for compiled, device, factor in (
            (replace(original, code_sha256="2" * 64), 0, 3),
            (replace(original, block_threads=256), 0, 3),
            (original, 1, 3),
            (original, 0, 2),
        ):
            with self.subTest(device=device, factor=factor), self.assertRaises(
                resources.ResourceRefusal
            ):
                proof.validate_for(compiled, device, factor)

    def test_missing_or_ambiguous_compiled_metadata_cannot_admit(self):
        entry = {
            ".name": "gpt_oss_moe",
            ".vgpr_count": 300,
            ".sgpr_count": 80,
            ".group_segment_fixed_size": 102400,
            ".private_segment_fixed_size": 0,
            ".wavefront_size": 32,
            ".max_flat_workgroup_size": 128,
        }
        metadata = {"amdhsa.kernels": [entry]}
        parsed = resources.CompiledResources.from_metadata(
            b"first binary", metadata, "gpt_oss_moe", 128
        )
        changed = resources.CompiledResources.from_metadata(
            b"second binary", metadata, "gpt_oss_moe", 128
        )
        self.assertNotEqual(parsed.code_sha256, changed.code_sha256)
        for bad in (
            {},
            {"amdhsa.kernels": [entry, entry]},
            {
                "amdhsa.kernels": [
                    {k: v for k, v in entry.items() if k != ".vgpr_count"}
                ]
            },
        ):
            with self.assertRaises(resources.ResourceRefusal):
                resources.CompiledResources.from_metadata(
                    b"binary", bad, "gpt_oss_moe", 128
                )
        with self.assertRaises(resources.ResourceRefusal):
            resources.CompiledResources.from_metadata(
                b"binary", metadata, "gpt_oss_moe", 256
            )

    def test_truncated_code_objects_fail_before_any_occupancy_query(self):
        for blob in (b"", b"\x7fELF\x02\x01", b"\x7fELF\x02\x01" + bytes(58)):
            with self.assertRaises(resources.ResourceRefusal):
                list(resources._metadata_notes(blob))


class RecipeTests(unittest.TestCase):
    def test_served_tp2_shapes_and_ownership(self):
        rank0, rank1 = Recipe(), Recipe(rank=1)
        self.assertEqual(rank0.intermediate_slice, (0, 1440))
        self.assertEqual(rank1.intermediate_slice, (1440, 2880))
        self.assertTrue(rank0.down_bias_owner)
        self.assertFalse(rank1.down_bias_owner)
        for recipe in (rank0, rank1):
            manifest = recipe.manifest()
            self.assertFalse(manifest["kernel_implemented"])
            self.assertEqual(manifest["stock_fc1"], {"m": 672, "n": 3072, "k": 2944})
            self.assertEqual(manifest["stock_fc2"], {"m": 672, "n": 2880, "k": 1536})
            self.assertEqual(manifest["experts_per_rank"], 128)
            self.assertIsNone(manifest["resident_ctas"])
            self.assertEqual(manifest["norm_features"], 2880)
            self.assertEqual(recipe.tensors()["w13"].shape, (128, 3072, 1536))
            self.assertEqual(recipe.tensors()["w2"].shape, (128, 3072, 768))
            self.assertEqual(recipe.tensors()["w13_scale"].shape, (128, 3072, 96))
            self.assertEqual(recipe.tensors()["w2_scale"].shape, (128, 3072, 48))
            self.assertEqual(recipe.tensors()["a13_scale"].shape, (1,))
            self.assertEqual(manifest["primary_port_base"]["source_arena_max_local_tokens"], 84)
            self.assertEqual(manifest["primary_port_base"]["source_ar_bucket_rows"], 168)
            self.assertEqual(manifest["primary_port_base"]["commit"], "fd9419597ad5b6b45370aa137552375aa9cd2219")
            plan = recipe.binding_plan()
            self.assertFalse(plan["routed_a_is_fp4"])
            self.assertTrue(plan["has_bias"])
            self.assertEqual(plan["shared_tile_has_bias"], 2)
            self.assertEqual(plan["shared_tile_bias_dtype"], "fp32")
            self.assertFalse(plan["candidate_is_validated"])
            self.assertEqual(plan["compute_fc1_k"], 2944)
            self.assertEqual(plan["live_intermediate"], 1440)
            self.assertEqual(plan["allocation_hidden"] % plan["first_compile_candidate"]["g2"]["tile_n"], 0)
            json.dumps(manifest)

    def test_graph_buckets_and_empty_rows(self):
        for rows in (0, 1, 8, 84, 168, 256):
            self.assertEqual(Recipe(rows=rows).valid_rows, rows)
            self.assertEqual(Recipe(rows=rows).manifest()["primary_port_base"]["source_ar_bucket_rows"] % 2, 0)
        self.assertEqual(Recipe(rows=168, valid_rows=151).valid_rows, 151)
        self.assertEqual(oracle.route_histogram([[1, 2, 3, 4], [999] * 4], valid_rows=1)[1:5], [1] * 4)
        self.assertEqual(sum(oracle.route_histogram([[999] * 4], valid_rows=0)), 0)

    def test_invalid_metadata_is_rejected(self):
        for fields in ({"rank": 2}, {"rows": -1}, {"rows": 2, "valid_rows": 3},
                       {"a13_scale": 0}, {"a2_scale": float("nan")},
                       {"alpha": float("inf")}, {"clamp_limit": -7}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                Recipe(**fields)
        for fields in ({"rank": True}, {"rows": 1.5}, {"valid_rows": False}):
            with self.assertRaises(TypeError):
                Recipe(**fields)


class NumericalTests(unittest.TestCase):
    def test_selected_softmax_not_full_softmax_or_sigmoid(self):
        logits = [2.0, -2.0, 1.0, 0.0, -1.0, 3.0]
        ids, weights = oracle.selected_topk(logits)
        self.assertEqual(ids, [5, 0, 2, 3])
        denominator = math.exp(3) + math.exp(2) + math.exp(1) + 1
        expected = [math.exp(x) / denominator for x in (3, 2, 1, 0)]
        for actual, target in zip(weights, expected):
            self.assertAlmostEqual(actual, target)
        self.assertAlmostEqual(sum(weights), 1)
        self.assertGreater(weights[0], math.exp(3) / sum(math.exp(x) for x in logits))
        self.assertNotAlmostEqual(weights[0], 1 / (1 + math.exp(-3)))

    def test_clamp_alpha_and_plus_one(self):
        self.assertAlmostEqual(oracle.swiglu_oai(20, 20), 56 / (1 + math.exp(-1.702 * 7)))
        self.assertAlmostEqual(oracle.swiglu_oai(2, -20), -12 / (1 + math.exp(-1.702 * 2)))
        self.assertAlmostEqual(oracle.swiglu_oai(-20, 2), -60 / (1 + math.exp(1.702 * 20)))
        self.assertEqual(oracle.swiglu_oai(3, -1), 0)
        self.assertGreater(abs(oracle.swiglu_oai(-7, 2)), abs(oracle.swiglu_oai(-20, 2)) * 1e6)

    def test_interleave_gate_up_before_padding(self):
        self.assertEqual(oracle.interleave_gate_up([11, 12, 13], [21, 22, 23], 4),
                         [11, 21, 12, 22, 13, 23, 0, 0])
        with self.assertRaises(ValueError):
            oracle.interleave_gate_up([1, 2], [3], 4)

    def test_mxfp4_nibbles_and_scale_tail(self):
        self.assertEqual(oracle.decode_mxfp4(0xF2), (1.0, -6.0))
        self.assertEqual(oracle.decode_mxfp4(0xF2, 128), (2.0, -12.0))
        self.assertEqual(oracle.decode_mxfp4(0, 127), (0.0, 0.0))
        with self.assertRaises(ValueError):
            oracle.decode_mxfp4(0, 255)

    def test_static_fp8_scales_and_round_to_even(self):
        self.assertEqual(oracle.static_fp8(1.0625, 1), 1.0)
        self.assertEqual(oracle.static_fp8(1.1875, 1), 1.25)
        self.assertEqual(oracle.static_fp8(-1.1875, 1), -1.25)
        self.assertEqual(oracle.static_fp8(0.001, 1), 2 ** -9)
        self.assertEqual(oracle.static_fp8(220, 1), 224)
        self.assertEqual(oracle.static_fp8(220, 0.5), 224)
        with self.assertRaises(ValueError):
            oracle.static_fp8(225, 0.5)
        self.assertEqual(oracle.static_fp8(0.9, 0.25), 0.875)
        self.assertAlmostEqual(oracle.static_fp8(0.9, 0.3), 0.9)

    def test_tp2_partial_sum_matches_full_expert_with_static_scales(self):
        x = [0.5, -1.5, 2, 0.25]
        gate = [[1, 0, 0.5, 0], [0, 1, 0, -1], [-1, 0, 0, 0], [0.5, 0, 1, 0]]
        up = [[0, 0, 1, 0], [0.5, -1, 0, 0], [0, 0, 0, 1], [1, 0.5, 0, 0]]
        down = [[1, 2, -1, 0.5], [-2, 1, 0.5, 1]]
        gb, ub, db = [0.5, 1, -0.5, 0], [1, -0.5, 0, 2], [0.75, -1.25]
        args = (x, gate, up, down, gb, ub, db)
        partials = [oracle.expert_partial(*args, rank=r, a13_scale=0.7, a2_scale=0.3) for r in (0, 1)]
        # Independent full-I materialization, with bias before activation.
        quantized_x = [oracle.static_fp8(v, 0.7) for v in x]
        acts = []
        for j in range(4):
            g = min(sum(gate[j][h] * quantized_x[h] for h in range(4)) + gb[j], 7)
            u = max(-7, min(sum(up[j][h] * quantized_x[h] for h in range(4)) + ub[j], 7))
            acts.append(oracle.static_fp8(g / (1 + math.exp(-1.702 * g)) * (u + 1), 0.3))
        expected = [sum(down[h][j] * acts[j] for j in range(4)) + db[h] for h in range(2)]
        for h in range(2):
            self.assertAlmostEqual(sum(p[h] for p in partials), expected[h], delta=1e-12)
        # Each route's bias is weighted, after the expert down projection.
        for h in range(2):
            self.assertAlmostEqual(sum(0.3 * p[h] for p in partials), 0.3 * expected[h], delta=1e-12)

    def test_down_bias_exactly_once(self):
        args = ([1], [[0], [0]], [[0], [0]], [[0, 0]], [0, 0], [0, 0], [3])
        self.assertEqual(oracle.expert_partial(*args, rank=0), [3])
        self.assertEqual(oracle.expert_partial(*args, rank=1), [0])

    def test_route_weight_precedes_bf16_slot_rounding(self):
        rows, weights = [[1.004], [0.0], [0.0], [0.0]], [0.3, 0.2, 0.1, 0.4]
        # Stock gluon path: BF16(1.004 * .3) = .30078125. The branch's unweighted
        # BF16 store then route multiply would return .302734375.
        self.assertEqual(oracle.combine_stock_routes(rows, weights), [0.30078125])
        self.assertEqual(oracle.bf16(oracle.bf16(1.004) * 0.3), 0.302734375)
        self.assertEqual(oracle.bf16(1.00390625), 1.0)  # BF16 midpoint, even lower
        self.assertEqual(oracle.bf16(1.01171875), 1.015625)  # midpoint, even upper

    def test_norm_uses_live_features_and_ignores_poison_padding(self):
        actual = oracle.rms_real_features([1, 2, 3, float("nan")], [2, 3, 4, float("nan")], 3)
        denominator = math.sqrt(14 / 3 + 1e-5)
        self.assertEqual(actual, [2 / denominator, 6 / denominator, 12 / denominator])


class RoutingTests(unittest.TestCase):
    def test_uniform_served_and_hot_profiles_are_distinct(self):
        results = []
        for active in (128, 87, 4):
            counts = [672 // active + (e < 672 % active) if e < active else 0 for e in range(128)]
            report = oracle.work_report(counts)
            self.assertEqual(report["routes"], 672)
            self.assertEqual(report["active_experts"], active)
            results.append(report)
        self.assertEqual([r["row_tiles"] for r in results], [128, 87, 24])
        self.assertEqual([r["largest_expert_row_tiles"] for r in results], [1, 1, 6])
        self.assertEqual(oracle.work_report([0] * 128)["workgroups"], 0)

    def test_invalid_live_routes_fail(self):
        for row in ([1, 1, 2, 3], [-1, 1, 2, 3], [128, 1, 2, 3], [1, 2, 3]):
            with self.assertRaises(ValueError):
                oracle.route_histogram([row])


if __name__ == "__main__":
    unittest.main()
