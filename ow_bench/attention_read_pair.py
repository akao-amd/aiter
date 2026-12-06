"""BRIEF.md v1 + Amendment1: stock B12 attention versus paired streaming reads."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

from ow_bench import attention_decode_sweep as sweep
from ow_bench import hbm_read_pair as pair
from ow_bench.power_sample import PowerSampler

BASELINE = pair.BASELINE
SLOTS, CONTEXT, TABLE_ROWS, CAPACITY = 168, 32768, 192, 131136
POOL_PAGES, POOL_BANKS = 196608, 4
FORMATS = ("bf16", "fp8-shift4")
NBYTES = SLOTS * CONTEXT * 4 * 64 * 2
PRODUCTION = (
    "aiter/ops/triton/attention/unified_attention.py",
    "aiter/ops/triton/_triton_kernels/attention/unified_attention.py",
    "aiter/ops/triton/_gluon_kernels/gfx1250/attention/unified_attention_reduce.py",
    "aiter/ops/triton/configs/gfx1250/gluon/attention/unified_attention/DEFAULT.json",
    "aiter/ops/triton/configs/gfx1250/triton/attention/unified_attention/DEFAULT.json",
)


def phase_schedule():
    return [
        dict(
            format=fmt,
            nbytes=NBYTES,
            round=round_id,
            name=name,
            phase=phase,
            selected=(
                "attention" if phase == "candidate" and name == "attention" else "read"
            ),
        )
        for fmt in FORMATS
        for round_id in range(2)
        for name in (
            ("read-control", "attention")
            if round_id == 0
            else ("attention", "read-control")
        )
        for phase in ("before", "candidate", "after")
    ]


def cpu_mapping():
    pages = CONTEXT // 64
    active = SLOTS * pages
    lower, upper = active // 2, POOL_PAGES - (active - active // 2)
    ids = np.arange(active, dtype=np.int64).reshape(SLOTS, pages)
    ids = np.where(ids >= lower, ids + upper - lower, ids)
    # Every declared table entry is backed, including unused prefetch columns.
    table = np.zeros((TABLE_ROWS, CAPACITY // 64), dtype=np.int32)
    table[:SLOTS, :pages] = ids[:, np.arange(pages)[::-1]]
    return table


def validate_cpu():
    table = cpu_mapping()
    assert table.shape == (192, 2049) and table.dtype == np.int32
    assert 0 <= int(table.min()) <= int(table.max()) < POOL_PAGES
    assert np.unique(table[:SLOTS, : CONTEXT // 64]).size == SLOTS * CONTEXT // 64
    assert int(table.max()) * 16384 > 2**31
    addresses = 0
    for row in (0, 1, SLOTS // 2 - 1, SLOTS // 2, SLOTS - 1, TABLE_ROWS - 1):
        for column in (0, 1, CONTEXT // 64 - 1, CONTEXT // 64, CAPACITY // 64 - 1):
            for token in (0, 63):
                for head in (0, 3):
                    for channel in (0, 63):
                        offset = (
                            int(table[row, column]) * 16384
                            + token * 256
                            + head * 64
                            + channel
                        )
                        assert 0 <= offset < POOL_PAGES * 16384
                        addresses += 1
    assert NBYTES == 2818572288 and NBYTES // 4 <= 2**30
    assert NBYTES // 4 % pair.mix.BLOCK == 0
    schedule = phase_schedule()
    assert len(schedule) == 24 and all(p["nbytes"] == NBYTES for p in schedule)
    assert {(p["format"], p["round"], p["name"], p["phase"]) for p in schedule} == {
        (f, r, n, p)
        for f in FORMATS
        for r in (0, 1)
        for n in ("read-control", "attention")
        for p in ("before", "candidate", "after")
    }
    return dict(
        status="pass",
        address_witnesses=addresses,
        metadata_rows=TABLE_ROWS,
        distinct_live_pages=SLOTS * CONTEXT // 64,
        requested_bytes_per_partition=NBYTES,
        phases=24,
        gpu_executed=False,
    )


def output_bank(dtype):
    nbytes = SLOTS * 32 * 64 * {torch.bfloat16: 2, torch.float8_e4m3fn: 1}[dtype]
    pool = torch.full((nbytes + 512,), 0xA5, dtype=torch.uint8, device="cuda")
    return pool, pool[256:-256].view(dtype).reshape(SLOTS, 32, 64)


def make_fixture(bank):
    torch.manual_seed(120520 + bank)
    dtype = torch.float8_e4m3fn
    table_cpu = cpu_mapping()
    table = torch.tensor(table_cpu, dtype=torch.int32, device="cuda")
    ids = torch.tensor(
        np.unique(table_cpu[:SLOTS, : CONTEXT // 64]), dtype=torch.int64, device="cuda"
    )
    pools, caches = {}, {}
    for name in ("k", "v"):
        pool = torch.empty((POOL_PAGES + 2, 64, 4, 64), dtype=dtype, device="cuda")
        pool.view(torch.uint8).fill_(0xA5)
        cache = pool[1:-1]
        cache.view(torch.uint8).fill_(0x7F)
        for begin in range(0, ids.numel(), 512):
            chosen = ids[begin : begin + 512]
            values = torch.randn(
                (chosen.numel(), 64, 4, 64), dtype=torch.float32, device="cuda"
            ).to(dtype)
            cache.view(torch.uint8)[chosen] = values.view(torch.uint8)
        pools[name], caches[name] = pool, cache
    q = torch.randn((SLOTS, 32, 64), dtype=torch.float32, device="cuda").to(dtype)
    q_scale = torch.ones((1,), dtype=torch.float32, device="cuda")
    kv_scale = torch.ones_like(q_scale)
    sinks = torch.randn((32,), dtype=torch.bfloat16, device="cuda")
    out_pool, out = output_bank(torch.bfloat16)
    call = dict(
        q=q,
        **caches,
        out=out,
        block_table=table,
        cu_seqlens_q=torch.arange(SLOTS + 1, dtype=torch.int32, device="cuda"),
        seqused_k=torch.full((SLOTS,), CONTEXT, dtype=torch.int64, device="cuda"),
        max_seqlen_q=1,
        max_seqlen_k=CAPACITY,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        softcap=0,
        backend="gluon",
        equal_seqlen_q=True,
        q_descale=q_scale,
        k_descale=kv_scale,
        v_descale=kv_scale,
        sinks=sinks,
    )
    return dict(
        bank=bank, call=call, pools=pools, out_pool=out_pool, lengths=[CONTEXT] * SLOTS
    )


def prelaunch(fixture):
    call = fixture["call"]
    assert call["q"].shape == call["out"].shape == (SLOTS, 32, 64)
    assert call["block_table"].shape == (TABLE_ROWS, CAPACITY // 64)
    assert bool(((call["block_table"] >= 0) & (call["block_table"] < POOL_PAGES)).all())
    assert bool((call["seqused_k"] == CONTEXT).all())
    assert (
        call["q"].dtype == torch.float8_e4m3fn and call["sinks"].dtype == torch.bfloat16
    )
    assert call["seqused_k"].dtype == torch.int64
    for name in ("q_descale", "k_descale", "v_descale"):
        assert call[name].dtype == torch.float32 and call[name].shape == (1,)
        assert bool((call[name] == 1).all())
    if call.get("output_scale") is not None:
        assert bool((call["output_scale"] == 2**-4).all())
    for name in ("k", "v"):
        cache = call[name]
        assert cache.shape == (POOL_PAGES, 64, 4, 64) and cache.stride() == (
            16384,
            256,
            64,
            1,
        )
        assert cache.storage_offset() == 16384
        assert bool((fixture["pools"][name][[0, -1]].view(torch.uint8) == 0xA5).all())


class KernelAudit:
    def __init__(self, kernel, role, records):
        self.kernel, self.role, self.records = kernel, role, records

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kw):
            if self.role == "producer":
                assert tuple(grid) == (2, SLOTS, 2)
                assert kw["NUM_SEGMENTS_PER_SEQ"] == 2 and kw["IS_Q_FP8"] is True
                assert (
                    kw["num_query_heads"] == 32
                    and kw["seq_lens_ptr"].dtype == torch.int64
                )
                assert kw["query_ptr"].shape == (SLOTS, 32, 64)
                assert kw["sink_ptr"].dtype == torch.bfloat16
                assert kw["segm_output_ptr"].dtype == torch.float32
                assert kw["segm_output_ptr"].shape == (SLOTS, 32, 2, 64)
                assert (kw["num_warps"], kw["num_stages"], kw["waves_per_eu"]) == (
                    1,
                    3,
                    2,
                )
            else:
                assert tuple(grid) == (SLOTS,)
                assert (kw["H"], kw["S"], kw["D"], kw["D_PAD"], kw["TILE_SIZE"]) == (
                    32,
                    2,
                    64,
                    64,
                    64,
                )
                assert kw["segm_output_ptr"].shape == (SLOTS, 32, 2, 64)
                assert kw["segm_output_ptr"].dtype == torch.float32
                assert (
                    kw["segm_max_ptr"].dtype
                    == kw["segm_expsum_ptr"].dtype
                    == torch.float32
                )
                assert (
                    kw["seq_lens_ptr"].dtype == torch.int64
                    and kw["segm_tiles_ptr"] is None
                )
                assert kw["output_ptr"].shape == (SLOTS, 32, 64)
                fp8 = kw["output_ptr"].dtype == torch.float8_e4m3fn
                assert kw["IS_FP8_OUT"] is fp8
                assert (kw["out_scale_ptr"] is not None) is fp8
                if fp8:
                    assert kw["out_scale_ptr"].dtype == torch.float32
                    assert kw["out_scale_ptr"].shape == (1,)
                assert kw["NUM_WARPS"] == kw["num_warps"] == 8
            binary = launch(**kw)
            assembly = binary.asm["amdgcn"]

            private = int(
                re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", assembly)[1]
            )
            assert private == 0
            self.records.append(
                dict(
                    role=self.role,
                    grid=list(grid),
                    cache_hash=binary.hash,
                    name=binary.metadata.name,
                    shared_bytes=binary.metadata.shared,
                    private_bytes=private,
                    vgpr=int(re.search(r"\.vgpr_count:\s+(\d+)", assembly)[1]),
                    sgpr=int(re.search(r"\.sgpr_count:\s+(\d+)", assembly)[1]),
                    num_warps=binary.metadata.num_warps,
                    output_dtype=(
                        str(kw["output_ptr"].dtype)
                        if self.role == "reduce"
                        else "torch.float32"
                    ),
                    assembly_sha256=hashlib.sha256(assembly.encode()).hexdigest(),
                )
            )
            return binary

        return audited


@contextmanager
def audit_launches(ua, records):
    with patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        KernelAudit(ua.kernel_unified_attention_decode_2h, "producer", records),
    ), patch.object(
        ua,
        "_reduce_segments_kernel_gfx1250",
        KernelAudit(ua._reduce_segments_kernel_gfx1250, "reduce", records),
    ):
        yield


def exact_outputs(fixtures, expected):
    assert len(fixtures) == len(expected) == POOL_BANKS
    for fixture, before in zip(fixtures, expected):
        prelaunch(fixture)
        actual = fixture["call"]["out"]
        assert torch.equal(actual.view(torch.uint8), before.view(torch.uint8))
        assert bool(torch.isfinite(actual.float()).all())
        assert bool((fixture["out_pool"][:256] == 0xA5).all())
        assert bool((fixture["out_pool"][-256:] == 0xA5).all())
    return dict(
        status="pass", exact=True, banks=len(fixtures), finite=True, guards_intact=True
    )


def make_attention_graph(ua, fixtures, fmt):
    records, expected = [], []
    reference = sweep.load_attention_reference().ref_paged_attn
    from aiter.ops.quant import per_token_quant_hip

    for fixture in fixtures:
        call = fixture["call"]
        prelaunch(fixture)
        bf16_pool, bf16 = output_bank(torch.bfloat16)
        with audit_launches(ua, records):
            ua.unified_attention(**dict(call, out=bf16))
        oracle = sweep.reference(call, fixture["lengths"], reference)
        torch.testing.assert_close(bf16.float(), oracle.float(), atol=0.15, rtol=0.15)
        if fmt == "fp8-shift4":
            fixture["out_pool"], call["out"] = output_bank(torch.float8_e4m3fn)
            call["output_scale"] = torch.full(
                (1,), 2**-4, dtype=torch.float32, device="cuda"
            )
        with audit_launches(ua, records):
            ua.unified_attention(**call)
        output = call["out"]
        error = dict(bank=fixture["bank"], format=fmt, reference_repo_tolerance=True)
        if fmt == "fp8-shift4":
            quant, scale = per_token_quant_hip(
                bf16.reshape(SLOTS, -1), quant_dtype=torch.float8_e4m3fn
            )
            dynamic = (quant.float() * scale.reshape(SLOTS, -1)).reshape(bf16.shape)
            actual = output.float() * call["output_scale"]
            denom = bf16.float().square().mean().sqrt().clamp_min(1e-12)
            rms = ((actual - bf16.float()).square().mean().sqrt() / denom).item()
            quant_rms = ((dynamic - bf16.float()).square().mean().sqrt() / denom).item()
            assert math.isfinite(rms) and rms <= 0.05 and rms <= 1.25 * quant_rms
            torch.testing.assert_close(actual, oracle.float(), atol=0.15, rtol=0.15)
            error.update(
                relative_rms_vs_bf16=rms,
                dynamic_quant_relative_rms=quant_rms,
                fixed_rms_limit=0.05,
                fixed_quant_ratio_limit=1.25,
            )
        fixture["numerics"] = error
        expected.append(output.clone())
        del bf16_pool, bf16, oracle
    graph = torch.cuda.CUDAGraph()
    retained = []
    with audit_launches(ua, records), torch.cuda.graph(graph):
        for i in range(pair.CALLS):
            retained.append(ua.unified_attention(**fixtures[i % POOL_BANKS]["call"]))
    assert all(
        a is fixtures[i % POOL_BANKS]["call"]["out"] for i, a in enumerate(retained)
    )
    graph.replay()
    exact_outputs(fixtures, expected)
    # A changed Q/K/V bank must remain visible through replay and fresh execution.
    replay_records = []
    for field in ("q", "k", "v"):
        target = fixtures[0]["call"][field].view(torch.uint8)
        target.bitwise_xor_(0x80)
        graph.replay()
        changed = fixtures[0]["call"]["out"].clone()
        before = expected[0].float()
        visible = (
            (changed.float() - before).square().mean().sqrt()
            / before.square().mean().sqrt().clamp_min(1e-12)
        ).item()
        assert math.isfinite(visible) and visible >= 0.02
        with audit_launches(ua, records):
            ua.unified_attention(**fixtures[0]["call"])
        assert torch.equal(
            changed.view(torch.uint8), fixtures[0]["call"]["out"].view(torch.uint8)
        )
        target.bitwise_xor_(0x80)
        graph.replay()
        exact_outputs(fixtures, expected)
        replay_records.append(
            dict(
                field=field,
                visible_relative_rms=visible,
                fresh_exact=True,
                restored_exact=True,
            )
        )
    assert len(records) == 2 * (2 * POOL_BANKS + pair.CALLS + 3)
    assert [r["role"] for r in records] == ["producer", "reduce"] * (
        2 * POOL_BANKS + pair.CALLS + 3
    )
    return dict(
        graph=graph,
        expected=expected,
        audit=records,
        replays=replay_records,
        retained=retained,
    )


def launch_read(control, n):
    # Capture the same original kernel calls directly; avoid nested graph replay.
    return pair.mix.read_mix[tuple(control["audit"]["grid"])](
        control["pool"][pair.mix.GUARD : -pair.mix.GUARD],
        control["bank"][1:-1],
        n,
        0,
        BLOCK=pair.mix.BLOCK,
        MIX=False,
        FULL=True,
        num_warps=pair.mix.WARPS,
        num_stages=1,
    )


def make_read_graph():
    n = NBYTES // 4
    controls, compiler = [], []
    for bank in range(POOL_BANKS):
        pool = torch.empty(
            (n + 2 * pair.mix.GUARD,), dtype=torch.float32, device="cuda"
        )
        pool[: pair.mix.GUARD].fill_(float("nan"))
        pool[-pair.mix.GUARD :].fill_(float("nan"))
        x = pool[pair.mix.GUARD : -pair.mix.GUARD]
        pair.mix.fill_pattern[(math.ceil(n / 4096),)](x, n, 1, TILE=4096, num_warps=4)
        control = pair.mix.make_graph(pool, n, 0, 1)
        control["pool"] = pool
        pair.mix.check_outputs(pool, control["bank"], n, 1)
        compiler.append(pair.mix.compiler_record(control["binary"], 0, True))
        controls.append(control)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(pair.CALLS):
            launch_read(controls[i % POOL_BANKS], n)
    replays = []
    for bias in (1, 17, 1):
        for control in controls:
            pair.mix.fill_pattern[(math.ceil(n / 4096),)](
                control["pool"][pair.mix.GUARD : -pair.mix.GUARD],
                n,
                bias,
                TILE=4096,
                num_warps=4,
            )
            control["bank"].fill_(pair.mix.SENTINEL)
        graph.replay()
        for bank, control in enumerate(controls):
            gate = pair.mix.check_outputs(control["pool"], control["bank"], n, bias)
            captured = control["bank"].clone()
            control["bank"].fill_(pair.mix.SENTINEL)
            binary = launch_read(control, n)
            assert binary.hash == control["binary"].hash
            assert torch.equal(captured, control["bank"])
            replays.append(dict(bank=bank, bias=bias, fresh_exact=True, **gate))
    return dict(graph=graph, controls=controls, compiler=compiler, replays=replays)


def worker(rank, physical, conn, directory):
    try:
        os.environ["HIP_VISIBLE_DEVICES"] = physical
        os.environ["TRITON_CACHE_DIR"] = str(directory / f"tc{rank}")
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.cuda.set_device(0)
        ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
        assert (
            ua.DEVICE_ARCH == "gfx1250"
            and ua._UA_PRIMARY_DECODE_SPLIT
            and ua._UA_DECODE_2H
        )
        result = dict(
            rank=rank,
            hip=physical,
            device=str(torch.cuda.get_device_properties(0)),
            completed=False,
            correctness=[],
            blocks=[],
            compiler=[],
        )

        def save():
            (directory / f"worker{rank}.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )

        save()
        fixtures = [make_fixture(i) for i in range(POOL_BANKS)]
        read = make_read_graph()
        result["read_correctness"] = read["replays"]
        result["compiler"].extend(dict(role="read", **r) for r in read["compiler"])
        for fmt in FORMATS:
            attention = make_attention_graph(ua, fixtures, fmt)
            result["correctness"].append(
                dict(
                    format=fmt,
                    numeric_rows=[f["numerics"] for f in fixtures],
                    graph_exact=True,
                    replays=attention["replays"],
                )
            )
            result["compiler"].extend(attention["audit"])
            save()
            conn.send(dict(kind="ready", rank=rank, format=fmt))
            for identity in (p for p in phase_schedule() if p["format"] == fmt):
                assert conn.recv() == dict(kind="prepare", identity=identity)
                selected = attention if identity["selected"] == "attention" else read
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
                assert command["kind"] == "measure" and command["identity"] == identity
                assert type(command["inner"]) is int and command["inner"] > 0
                delay = command["start_epoch_s"] - time.time()
                assert 0 < delay < 2
                time.sleep(delay)
                timing = pair.mix.event_samples(
                    selected["graph"], pair.CALLS, 6, command["inner"]
                )
                audit = dict(
                    selected=identity["selected"],
                    graph_calls=pair.CALLS,
                    banks=POOL_BANKS,
                    nbytes=NBYTES,
                    format=fmt,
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
                if identity["selected"] == "attention":
                    gate = exact_outputs(fixtures, attention["expected"])
                else:
                    for control in read["controls"]:
                        pair.mix.check_outputs(
                            control["pool"], control["bank"], NBYTES // 4, 1
                        )
                    gate = dict(
                        status="pass", exact=True, banks=POOL_BANKS, guards_intact=True
                    )
                result["blocks"].append(
                    dict(**identity, timing=timing, audit=audit, output_gate=gate)
                )
                save()
                conn.send(
                    dict(kind="checked", rank=rank, identity=identity, output_gate=gate)
                )
            assert conn.recv() == dict(kind="release", format=fmt)
            del attention
        assert len(result["blocks"]) == 24 and len(result["correctness"]) == 2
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
    assert os.environ.get("AITER_UA_PRIMARY_DECODE_SPLIT") == "1"
    assert os.environ.get("AITER_UA_DECODE_2H") == "1"
    assert os.environ.get("AITER_TRITON_ONLY", "0") == "0"
    root = Path(__file__).resolve().parents[1]
    production = {}
    for name in PRODUCTION:
        current = (root / name).read_bytes()
        parent = subprocess.check_output(
            ["git", "show", BASELINE + ":" + name], cwd=root
        )
        assert current == parent
        production[name] = hashlib.sha256(current).hexdigest()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    directory = args.json.parent / (args.json.stem + "_workers")
    directory.mkdir(exist_ok=False)
    result = dict(
        brief="v1",
        amendment=1,
        kind="attention_read_pair",
        completed=False,
        diagnostic_only=True,
        nomination_allowed=False,
        numerical_bounds_changed=False,
        baseline_aiter=BASELINE,
        aiter_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        production_sha256=production,
        helper_sha256=hashlib.sha256(
            (root / "ow_bench/hbm_read_mix.py").read_bytes()
        ).hexdigest(),
        protocol_sha256=hashlib.sha256(
            (root / "ow_bench/hbm_read_pair.py").read_bytes()
        ).hexdigest(),
        sampler_sha256=hashlib.sha256(
            (root / "ow_bench/power_sample.py").read_bytes()
        ).hexdigest(),
        hip=torch.version.hip,
        torch=torch.__version__,
        same_card_basis="Controller lane.py maps (2*k,2*k+1) to one physical card",
        hip_visible_devices=",".join(ids),
        runner_twin_busy=0,
        active_partitions=2,
        power_physical_hip=ids[0],
        power_streams=1,
        triton=pair.mix.triton.__version__,
        cpu=cpu,
        blocks=[],
        idle=[],
        workers=[],
        qualification="Stock B12 producer+reduce and a four-bank .cg read at the same logical bytes. Actual HBM transactions and serving distribution/inter-kernel state are not measured; no hardware ceiling or serving gain claim.",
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
    )


if __name__ == "__main__":
    main()
