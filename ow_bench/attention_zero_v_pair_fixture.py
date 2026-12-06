"""BRIEF v1 + Amendment1: compose the owned producer and ordered writer.

All data are private synthetic QK patterns. The stock writer, certified
writer, measured producer and diagnostic counter share the same backing.
Only the measured producer is used in timed graphs.
"""

from dataclasses import asdict
import hashlib
import json
import math
import os
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ow_bench import attention_zero_v_prefetch_unit as unit
from ow_bench import attention_zero_v_pair_pattern as pattern
from ow_bench.attention_v_device_owner import DeviceVOwner, OwnershipError
from ow_bench.attention_v_device_revocation_unit import TorchRuntime, snapshot
from ow_bench.attention_zero_v_pair_counter import _kernel_attention_zero_v_pair_counter
from ow_bench.attention_zero_v_pair_writer import Writer

FIELDS = (
    "full_pages",
    "zero_pair_pages",
    "zero_to_zero",
    "zero_to_nonzero",
    "nonzero_to_zero",
    "nonzero_to_nonzero",
    "first_zero",
    "last_zero",
    "zero_runs",
    "predictor_skipped_v_pages",
    "actual_omitted_v_pages",
    "unknown_zero_pair_pages",
)
PARTIALS = ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr")
_ORIGINAL_NATIVE_RECORD = unit.native_record


def save_native(binary, role):
    assert unit.triton.__version__ == "3.9.0"
    row = _ORIGINAL_NATIVE_RECORD(binary, role)
    meta = binary.metadata
    metadata = dict(
        num_warps=meta.num_warps,
        num_ctas=meta.num_ctas,
        num_stages=meta.num_stages,
        shared=meta.shared,
        triton_version="3.9.0",
        arch="gfx1250",
        name=binary.name,
    )
    assert meta.num_ctas == 1
    path = (
        Path(os.environ["CODEXA_REQ47_OUT"])
        / "native"
        / (role + "_" + row["bundle_sha256"] + ".metadata.json")
    )
    raw = (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == raw
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    row.update(metadata_file=path.name, metadata_sha256=hashlib.sha256(raw).hexdigest())
    # Retain the compiler's own complete metadata and loaded code object.
    # Join cached IR to the exact CompiledKernel returned by the launch,
    # rather than treating our selected metadata snapshot as that receipt.
    cache = binary.metadata_group
    paths = [Path(p) for p in cache.values()]
    meta_path = next(p for p in paths if p.suffix == ".json")
    assert sum(p.suffix == ".json" for p in paths) == 1
    cache_raw = meta_path.read_bytes()
    cache_meta = json.loads(cache_raw)
    assert cache_meta["hash"] == binary.hash
    assert cache_meta["target"] == dict(backend="hip", arch="gfx1250", warp_size=32)
    assert cache_meta["triton_version"] == "3.9.0"
    for field in ("name", "shared", "num_warps", "num_ctas", "num_stages"):
        assert cache_meta[field] == getattr(meta, field)
    payloads = {}
    suffixes = {Path(n).suffix[1:] for n in row["artifacts"]} | {"hsaco"}
    for suffix in sorted(suffixes):
        matches = [p for p in paths if p.suffix == "." + suffix]
        assert len(matches) == 1
        payload = matches[0].read_bytes()
        loaded = binary.asm[suffix]
        assert payload == (loaded.encode() if isinstance(loaded, str) else loaded)
        payloads[suffix] = hashlib.sha256(payload).hexdigest()
    native_root = path.parent
    extra = {
        role + "_" + binary.hash + ".cache.json": cache_raw,
        role + "_" + payloads["hsaco"] + ".hsaco": binary.asm["hsaco"],
    }
    for filename, content in extra.items():
        target = native_root / filename
        if target.exists():
            assert target.read_bytes() == content
        else:
            with target.open("xb") as stream:
                stream.write(content)
    row.update(
        cache_hash=binary.hash,
        cache_payloads=payloads,
        cache_metadata_file=next(n for n in extra if n.endswith(".json")),
        cache_metadata_sha256=hashlib.sha256(cache_raw).hexdigest(),
        code_object_file=next(n for n in extra if n.endswith(".hsaco")),
        code_object_sha256=payloads["hsaco"],
    )
    return row


def cache_gate(root, native):
    expected_suffixes = {"ttgir", "llir", "amdgcn"}
    if native["role"] != "stock-reduce":
        expected_suffixes.add("ttir")
    assert set(native["cache_payloads"]) == expected_suffixes | {"hsaco"}
    by_suffix = {Path(n).suffix[1:]: d for n, d in native["artifacts"].items()}
    assert set(by_suffix) == expected_suffixes
    assert len(native["artifacts"]) == len(expected_suffixes)
    assert native["cache_payloads"] == dict(
        by_suffix, hsaco=native["code_object_sha256"]
    )
    for key, digest in (
        ("cache_metadata_file", "cache_metadata_sha256"),
        ("code_object_file", "code_object_sha256"),
    ):
        name = native[key]
        assert Path(name).name == name
        assert (
            hashlib.sha256((root / "native" / name).read_bytes()).hexdigest()
            == native[digest]
        )
    metadata = json.loads((root / "native" / native["cache_metadata_file"]).read_text())
    assert metadata["hash"] == native["cache_hash"]
    assert metadata["target"] == dict(backend="hip", arch="gfx1250", warp_size=32)
    assert metadata["triton_version"] == "3.9.0"
    assert metadata["num_ctas"] == 1
    assert (
        metadata["name"],
        metadata["num_warps"],
        metadata["num_stages"],
        metadata["shared"],
    ) == (
        native["name"],
        native["warps"],
        native["stages"],
        native["shared"],
    )
    for key in ("global_scratch_size", "profile_scratch_size"):
        assert metadata.get(key, 0) == 0
    return metadata


def patterns(bank, workload, live=168, pages=512):
    assert bank in range(4) and workload in ("adjacency", "no-zero")
    assert 0 < live <= 168 and pages % 2 == 0 and 8 <= pages <= 512
    ref = json.loads(
        (pattern.HERE / "data/attention_zero_v_pair_reference.json").read_text()
    )
    result = []
    for segment in range(2):
        z = pattern.make_pattern(ref["segments"][segment]["totals"], segment, bank)
        z = z[: 2 * live, : pages // 2].copy()
        if workload == "no-zero":
            z[:] = False
        # The last logical page of seq0 maps to physical page0. It contains
        # sink slot0, which remains unknown and cannot be omitted.
        if segment == 1:
            z[:2, -1] = False
        result.append(z.reshape(live, 2, pages // 2))
    return np.concatenate(result, axis=2)


def expected_counts(zero):
    """Independent vector CPU oracle for primary and bounded native counts."""
    assert zero.dtype == np.bool_ and zero.ndim == 3 and zero.shape[1] == 2
    assert 0 < zero.shape[0] <= 168 and zero.shape[2] % 2 == 0
    pages = zero.shape[2] // 2
    z = zero.reshape(zero.shape[0], 2, 2, pages)
    values = np.zeros((*z.shape[:3], len(FIELDS)), dtype=np.int32)
    for seq in range(zero.shape[0]):
        for pair in range(2):
            for segment in range(2):
                v = z[seq, pair, segment]
                p, n = v[:-1], v[1:]
                zz, zn, nz, nn = [
                    int(t.sum()) for t in (p & n, p & ~n, ~p & n, ~p & ~n)
                ]
                first, last = int(v[0]), int(v[-1])
                omitted = zz + (first if segment == 0 else 0)
                values[seq, pair, segment] = [
                    pages,
                    int(v.sum()),
                    zz,
                    zn,
                    nz,
                    nn,
                    first,
                    last,
                    first + nz,
                    omitted,
                    omitted,
                    0,
                ]
    segments = [
        {name: int(values[:, :, seg, i].sum()) for i, name in enumerate(FIELDS)}
        for seg in range(2)
    ]
    return values, segments


def make_fixture(spec, bank, fmt, workload):
    f = unit.fixtures.make_fixture(spec, bank, fmt)
    z = patterns(bank, workload, spec.live, spec.context // 64)
    ids = f["table_cpu"][: spec.live, : spec.context // 64]
    # Each table page is unique. All declared metadata entries remain backed.
    assert np.unique(ids).size == ids.size
    for begin in range(0, spec.live, 4):
        end = min(begin + 4, spec.live)
        pages = torch.tensor(
            ids[begin:end].reshape(-1), dtype=torch.int64, device="cuda"
        )
        zero = torch.tensor(
            z[begin:end].transpose(0, 2, 1).reshape(-1, 2), device="cuda"
        )
        values = torch.where(zero, -2.0, 0.0)
        values = values[:, None, :, None, None].expand(-1, 64, 2, 2, 64)
        values = values.reshape(-1, 64, 4, 64).to(unit.fixtures.FP8)
        f["call"]["k"].view(torch.uint8)[pages] = values.view(torch.uint8)
    f["call"]["q"].fill_(1)
    f["call"]["sinks"].zero_()
    f["q_storage_before"] = f["q_pool"].clone()
    f["workload"], f["zero_pattern"] = workload, z
    unit.certificate_storage(f)
    unit.publish(f, "valid")
    f["certificate"][0].zero_()
    runtime = TorchRuntime(f)
    owner = DeviceVOwner(runtime)
    owner.arm_private_fixture()
    writer = Writer(f)
    f.update(runtime=runtime, owner=owner, writer=writer)
    return f


def native_writer(record, role):
    binary = record["compiled"]
    saved = save_native(binary, role)
    saved.update(
        grid=record["grid"], tokens=record["tokens"], capacity=record["capacity"]
    )
    assert binary.metadata.num_ctas == 1 and binary.metadata.num_stages == 2
    assert binary.metadata.num_warps == record["warps"]
    return saved


def tiled_global_V_store(text, ttgir, start, end):
    """Recognise the paired writer's global V store by pointer and location."""
    signature = next(line for line in ttgir.splitlines() if "tt.func public @" in line)
    formals = re.findall(r"(%[\w.]+)\s*:", signature)
    assert formals.count("%value_cache_ptr") == 1
    header = next(
        line for line in text.splitlines() if "define amdgpu_kernel void @" in line
    )
    arguments = re.findall(r"%[\w.]+", header.split("(", 1)[1])
    root = arguments[formals.index("%value_cache_ptr")]
    definitions = dict(re.findall(r"^\s*(%[\w.]+) = (.*)$", text, re.M))

    def global_root(pointer):
        visited = set()
        while pointer != root:
            assert pointer not in visited
            visited.add(pointer)
            match = re.match(
                r"getelementptr(?: inbounds)? \w+, ptr addrspace\(1\) (%[\w.]+),",
                definitions.get(pointer, ""),
            )
            if match is None:
                return False
            pointer = match[1]
        return True

    stores = [
        m
        for m in re.finditer(
            r"^\s*store <2 x i32> %[\w.]+, ptr addrspace\(1\) (%[\w.]+), align 8, !dbg !(\d+)$",
            text,
            re.M,
        )
        if global_root(m[1])
    ]
    assert len(stores) == 1
    store = stores[0]
    assert start < store.start() < store.end() < end
    source_line = re.search(rf"^!{store[2]} = !DILocation\(line: (\d+),", text, re.M)
    assert source_line
    ir_definitions = dict(re.findall(r"^\s*(%[\w.]+) = (.*)$", ttgir, re.M))

    def ir_V_root(pointer):
        visited = set()
        while pointer != "%value_cache_ptr":
            assert pointer not in visited
            visited.add(pointer)
            match = re.match(
                r"(?:tt\.(?:splat|addptr|expand_dims|broadcast)|ttg\.convert_layout) (%[\w.]+)",
                ir_definitions.get(pointer, ""),
            )
            if match is None:
                return False
            pointer = match[1]
        return True

    ir_stores = [
        m
        for m in re.finditer(
            r"^\s*tt\.store (%[\w.]+),[^\n]*loc\((#loc[\w]*)\)$",
            ttgir,
            re.M,
        )
        if ir_V_root(m[1])
    ]
    assert len(ir_stores) == 1
    location = re.search(
        rf'^{ir_stores[0][2]} = loc\("[^"\n]+":(\d+):\d+\)', ttgir, re.M
    )
    assert location and location[1] == source_line[1]


def writer_ordering(text, ttgir, assembly, warps):
    """Tiled buffer/global V stores retain fences; untiled keeps atomicrmw."""
    assert warps in (1, 4)
    count = 1 if warps == 4 else 2
    ops = re.findall(r"^\s+(\w*atomic\w*)\b", assembly, re.M)
    assert len(ops) == 2 * count
    assert sum(op.endswith("and_b64") for op in ops) == count
    assert sum(op.endswith("or_b64") for op in ops) == count
    assert len(re.findall(r"global_inv\s+scope:SCOPE_DEV", assembly)) == count
    assert len(re.findall(r"global_wb\s+scope:SCOPE_DEV", assembly)) == count
    if warps == 4:
        acquire = 'fence syncscope("agent") acquire'
        release = 'fence syncscope("agent") release'
        assert text.count(acquire) == text.count(release) == 1
        start, end = text.index(acquire), text.index(release)
        assert start < end
        if "raw.ptr.buffer.store." not in text[start:end]:
            tiled_global_V_store(text, ttgir, start, end)
        assert "raw.ptr.buffer.atomic.and.i64" in text[:start]
        assert "raw.ptr.buffer.atomic.or.i64" in text[end:]
        assert not re.findall(r"atomicrmw ", text)
        assert re.findall(
            r"amdg\.buffer_atomic_rmw (and, acquire|or, release), gpu,", ttgir
        ) == ["and, acquire", "or, release"]
    else:
        atomics = list(
            re.finditer(
                r"^.*atomicrmw (and|or) .*syncscope\(\"agent\"\) (acquire|release),.*$",
                text,
                re.M,
            )
        )
        assert [(m[1], m[2]) for m in atomics] == [
            ("and", "acquire"),
            ("or", "release"),
        ] * 2
        assert len(re.findall(r"atomicrmw ", text)) == 4
        for a, b in zip(atomics[::2], atomics[1::2], strict=True):
            assert "raw.ptr.buffer.store." in text[a.end() : b.start()]
        assert (
            re.findall(r"tt\.atomic_rmw (and, acquire|or, release), gpu,", ttgir)
            == ["and, acquire", "or, release"] * 2
        )
    return dict(
        status="pass",
        atomic_pairs=count,
        invalidate_before_V_store=True,
        publish_after_V_store=True,
    )


def launch(f, candidate, keep=True):
    assert type(candidate) is bool
    with f["owner"].trusted_submission(), patch.object(
        unit, "native_record", save_native
    ):
        w = f["writer"].launch(candidate)
        captured = unit.launch(f, candidate, snapshot=False)
    if not keep:
        return captured
    torch.cuda.synchronize()
    result = snapshot(captured, f)
    result["writer_native"] = native_writer(
        w, "writer-cert" if candidate else "writer-stock"
    )
    return result


def parity(actual, expected, f, nonfinite=False):
    live = torch.arange(f["spec"].slots, device="cuda") < f["spec"].live
    metrics = {}
    for name in PARTIALS:
        a, b = actual[name][live], expected[name][live]
        masks = torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(
            torch.isinf(a), torch.isinf(b)
        )
        exact = torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
        assert masks
        if name != "segm_output_ptr":
            assert exact, (name, "max/expsum association")
        else:
            torch.testing.assert_close(a, b, atol=0.015, rtol=0.01, equal_nan=nonfinite)
        metrics[name] = dict(bytes_exact=exact, nonfinite_masks_exact=masks)
    a, b = actual["output"][live].float(), expected["output"][live].float()
    assert torch.equal(torch.isnan(a), torch.isnan(b))
    assert torch.equal(torch.isinf(a), torch.isinf(b))
    torch.testing.assert_close(a, b, atol=0.015, rtol=0.01, equal_nan=nonfinite)
    assert torch.equal(
        actual["output"].view(torch.uint8)[~live],
        expected["output"].view(torch.uint8)[~live],
    )
    if nonfinite:
        assert int(torch.isnan(b).sum()) > 0
        rms, maximum = None, None
    else:
        assert bool(torch.isfinite(a).all() & torch.isfinite(b).all())
        delta = a - b
        rms = float(
            delta.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)
        )
        maximum = float(delta.abs().max())
        assert math.isfinite(rms) and rms <= 0.002
    unit.fixtures.guards(f)
    unit.certificate_guards(f)
    f["runtime"].guards()
    f["writer"].guards()
    return dict(
        status="pass",
        partials=metrics,
        relative_rms=rms,
        max_abs=maximum,
        output_bytes_exact=torch.equal(
            actual["output"].view(torch.uint8)[live],
            expected["output"].view(torch.uint8)[live],
        ),
        nonfinite=nonfinite,
        empty_bytes_exact=True,
        guards_intact=True,
    )


def reference(f, actual):
    """FP32 softmax/PV oracle for the declared constant QK geometry."""
    spec, z = f["spec"], f["zero_pattern"]
    values = []
    for seq in range(spec.live):
        pages = torch.tensor(
            f["table_cpu"][seq, : spec.context // 64], dtype=torch.int64, device="cuda"
        )
        v = f["call"]["v"].view(torch.uint8)[pages].view(unit.fixtures.FP8).float()
        zero = torch.tensor(z[seq].T, device="cuda").repeat_interleave(2, dim=1)
        weights = torch.where(zero, math.exp(-16), 1.0)
        denom = 1 + weights.sum(dim=0) * 64
        out = (v * weights[:, None, :, None]).sum(dim=(0, 1)) / denom[:, None]
        values.append(out.repeat_interleave(8, dim=0))
    oracle = torch.stack(values)
    scale = f["call"].get("output_scale")
    out = actual["output"][: spec.live].float()
    dequant = out if scale is None else out * scale
    assert bool(torch.isfinite(oracle).all() & torch.isfinite(dequant).all())
    torch.testing.assert_close(dequant, oracle, atol=0.15, rtol=0.15)
    calibration = None
    if scale is not None:
        baseline = oracle.bfloat16().float()
        dynamic_scale = baseline.abs().flatten(1).amax(dim=1).clamp_min(1e-12) / 448
        dynamic = (baseline / dynamic_scale[:, None, None]).clamp(-448, 448).to(
            unit.fixtures.FP8
        ).float() * dynamic_scale[:, None, None]
        norm = baseline.square().mean().sqrt().clamp_min(1e-12)
        fixed_rms = float((dequant - baseline).square().mean().sqrt() / norm)
        dynamic_rms = float((dynamic - baseline).square().mean().sqrt() / norm)
        assert math.isfinite(fixed_rms) and fixed_rms <= 0.05
        assert math.isfinite(dynamic_rms) and fixed_rms <= 1.25 * dynamic_rms
        calibration = dict(
            relative_rms=fixed_rms,
            dynamic_quant_rms=dynamic_rms,
            rms_limit=0.05,
            quant_ratio_limit=1.25,
            baseline="FP32 softmax/PV oracle rounded to BF16",
        )
    return dict(
        status="pass",
        atol=0.15,
        rtol=0.15,
        finite=True,
        elements=spec.live * 32 * 64,
        calibration=calibration,
        qk_constant_geometry=True,
        P8_zeros_counted_separately=True,
    )


def counter(f):
    shape = (f["spec"].slots, 2, 2, 12)
    backing = torch.full(
        (math.prod(shape) + 128,), -1234567, dtype=torch.int32, device="cuda"
    )
    stats = backing[64:-64].reshape(shape)
    target = _kernel_attention_zero_v_pair_counter

    class Spy:
        def __getitem__(self, grid):
            def run(**kw):
                kw["page_stats_ptr"] = stats
                return target[grid](**kw)

            return run

    # The public wrapper and reduce remain the actual B14 path.
    with patch.object(unit, "_kernel_attention_zero_v_prefetch", Spy()), patch.object(
        unit, "native_record", save_native
    ), f["owner"].trusted_submission():
        counted = unit.launch(f, True)
    assert bool((backing[:64] == -1234567).all() & (backing[-64:] == -1234567).all())
    live = f["spec"].live
    assert bool((stats[live:] == -1234567).all())
    values = stats[:live].cpu().numpy()
    expected, segments = expected_counts(f["zero_pattern"])
    assert np.array_equal(values, expected), (
        values.sum((0, 1, 2)).tolist(),
        expected.sum((0, 1, 2)).tolist(),
    )
    return counted, dict(
        status="pass",
        exact_CPU_pattern=True,
        segments=segments,
        fields=list(FIELDS),
        pattern_sha256=hashlib.sha256(f["zero_pattern"].tobytes()).hexdigest(),
        statistics_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
        diagnostic_only=True,
        timed=False,
        guards_intact=True,
    )


def validate(f):
    owner, writer = f["owner"], f["writer"]
    assert owner.state == "armed" and int(f["ownership_enable"].item()) == 1
    pages = torch.tensor(writer.slots, device="cuda") // 64
    original = {
        name: f["call"][name].view(torch.uint8)[pages, 63].clone()
        for name in ("k", "v")
    }
    stock = launch(f, False)
    candidate = launch(f, True)
    initial = parity(candidate, stock, f)
    oracle = reference(f, stock)
    for name in ("k", "v"):
        assert torch.equal(f["call"][name].view(torch.uint8)[pages, 63], original[name])
    assert bool((f["certificate"][pages[pages > 0]] == -1).all())
    counted, counts = counter(f)
    counter_parity = parity(counted, stock, f)
    graphs, retained, replays = {}, {}, []
    for name, enabled in (("stock", False), ("candidate", True)):
        # Warm the exact composed launch before capture. No tensor allocation
        # or CPU synchronization is allowed in a captured submission.
        launch(f, enabled, keep=False)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with owner.trusted_submission(capture=True), torch.cuda.graph(graph):
            retained[name] = launch(f, enabled, keep=False)
        graphs[name] = graph
    for name in graphs:
        with owner.trusted_submission():
            graphs[name].replay()
        torch.cuda.synchronize()
        replays.append(
            dict(name=name, parity=parity(snapshot(retained[name], f), stock, f))
        )
    # Visible V content changes use trusted invalidate-before-write. The
    # repeated writer's source changes too, so it cannot erase this witness.
    for name in ("k", "v"):
        source = writer.k if name == "k" else writer.v
        before = source.clone()
        cache = f["call"][name]
        saved = cache.view(torch.uint8).clone()
        with owner.trusted_submission():
            f["certificate"].zero_()
            if name == "k":
                # Concentrate mass on the first page in every sequence. This
                # changes the no-zero workload too, rather than flipping +0
                # to -0. The repeated last-token writer cannot erase it.
                first_pages = torch.tensor(
                    f["table_cpu"][: f["spec"].live, 0],
                    dtype=torch.int64,
                    device="cuda",
                )
                cache.view(torch.uint8)[first_pages] = torch.full(
                    (f["spec"].live, 64, 4, 64),
                    2.0,
                    dtype=unit.fixtures.FP8,
                    device="cuda",
                ).view(torch.uint8)
            else:
                cache.view(torch.uint8).bitwise_xor_(0x80)
                source.neg_()
            graphs["candidate"].replay()
        torch.cuda.synchronize()
        actual = snapshot(retained["candidate"], f)
        fresh = launch(f, False)
        changed = parity(actual, fresh, f)
        a = actual["output"][: f["spec"].live].float()
        b = stock["output"][: f["spec"].live].float()
        visible = float(
            (a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)
        )
        assert math.isfinite(visible) and visible >= 0.02
        with owner.trusted_submission():
            cache.view(torch.uint8).copy_(saved)
            source.copy_(before)
        unit.publish(f, "valid")
        f["certificate"][0].zero_()
        with owner.trusted_submission():
            graphs["candidate"].replay()
        torch.cuda.synchronize()
        restored = parity(snapshot(retained["candidate"], f), stock, f)
        replays.append(
            dict(
                name=name,
                changed=changed,
                restored=restored,
                visible_relative_rms=visible,
            )
        )
    return (
        dict(
            spec=asdict(f["spec"]),
            bank=f["bank"],
            format=f["format"],
            workload=f["workload"],
            status="pass",
            eager=initial,
            counter_parity=counter_parity,
            counter=counts,
            replays=replays,
            writer_bytes_preserved=True,
            owner_live=True,
            stock_reference=oracle,
            native=[
                stock["writer_native"],
                candidate["writer_native"],
                stock["native"],
                stock["reduce_native"],
                candidate["native"],
                counted["native"],
            ],
        ),
        stock,
    )


def native_gate(root, row):
    from ow_bench.check_attention_v_device_revocation_result import dynamic_flag

    for native in row["native"]:
        cache_gate(root, native)
        for name, digest in native["artifacts"].items():
            assert Path(name).name == name
            assert (
                hashlib.sha256((root / "native" / name).read_bytes()).hexdigest()
                == digest
            )
        assert native["private"] == 0 and 0 < native["vgpr"] <= 508
        asm_name = next(
            name for name in native["artifacts"] if name.endswith(".amdgcn")
        )
        asm = (root / "native" / asm_name).read_text()
        assert int(re.search(r"\.vgpr_count:\s+(\d+)", asm)[1]) == native["vgpr"]
        assert (
            int(re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", asm)[1])
            == native["private"]
        )
        ttgir = next(name for name in native["artifacts"] if name.endswith(".ttgir"))
        module = (root / "native" / ttgir).read_text()
        assert f'"ttg.num-warps" = {native["warps"]} : i32' in module
        assert '"ttg.num-ctas" = 1 : i32' in module
        metadata = root / "native" / native["metadata_file"]
        assert (
            hashlib.sha256(metadata.read_bytes()).hexdigest()
            == native["metadata_sha256"]
        )
        actual = json.loads(metadata.read_text())
        assert actual["num_ctas"] == 1 and actual["arch"] == "gfx1250"
        assert actual["triton_version"] == "3.9.0"
        assert (actual["num_warps"], actual["num_stages"], actual["shared"]) == (
            native["warps"],
            native["stages"],
            native["shared"],
        )
        if native["role"] == "writer-cert":
            llir = next(name for name in native["artifacts"] if name.endswith(".llir"))
            text = (root / "native" / llir).read_text()
            writer_ordering(text, module, asm, native["warps"])
    assert [n["role"] for n in row["native"]] == [
        "writer-stock",
        "writer-cert",
        "stock-producer",
        "stock-reduce",
        "candidate",
        "candidate",
    ]
    for native in row["native"][4:]:
        dynamic_flag(root, native)
    # Only the diagnostic bundle may have the extra statistics pointer.
    for index in (4, 5):
        ttir = next(
            name for name in row["native"][index]["artifacts"] if name.endswith(".ttir")
        )
        text = (root / "native" / ttir).read_text()
        assert ("%page_stats_ptr:" in text) is (index == 5)


def bounded(root):
    spec = unit.fixtures.Spec("pair-bounded", 168, 3, 512, 131136, 64)
    rows = []
    for fmt in ("bf16", "fp8-shift4"):
        f = make_fixture(spec, 0, fmt, "adjacency")
        row, _ = validate(f)
        native_gate(root, row)
        # The writer only touches token63 on each sequence's last page.
        # Poison token0 on a different page after a permanent writable handoff;
        # the same captured candidate must see the disabled device flag.
        graph = torch.cuda.CUDAGraph()
        launch(f, True, keep=False)
        torch.cuda.synchronize()
        with f["owner"].trusted_submission(capture=True), torch.cuda.graph(graph):
            captured = launch(f, True, keep=False)
        alias = f["owner"].export()
        assert alias is f["call"]["v"] and f["owner"].state == "revoked"
        page = int(f["table_cpu"][1, 0])
        assert page not in [slot // 64 for slot in f["writer"].slots]
        assert int(f["certificate"][page, 0].item()) == -1
        alias.view(torch.uint8)[page, 0, 0, 0] = 0x7F
        expected = launch(f, False)
        with f["owner"].trusted_submission():
            graph.replay()
        torch.cuda.synchronize()
        revoked = parity(snapshot(captured, f), expected, f, nonfinite=True)
        assert int(f["certificate"][page, 0].item()) == -1
        assert int(f["ownership_enable"].item()) == 0
        try:
            f["owner"].arm_private_fixture()
        except OwnershipError:
            pass
        else:
            raise AssertionError("Revoked private owner rearmed")
        row["revoked_stale_nan"] = revoked
        row["permanent_revoke"] = True
        rows.append(row)
        del f
    return dict(
        brief="v1 + Amendment1",
        completed=True,
        bounded_rows=rows,
        production_ownership_migration=False,
        nomination_allowed=False,
    )
