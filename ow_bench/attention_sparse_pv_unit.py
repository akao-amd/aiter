"""BRIEF v1 + Amendment1: bounded plain-cache sparse-PV native unit.

Fixed allocations, exact finite products, input canaries and content replay.
This does not establish full-attention FP8 numerics or gross-joule savings.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import torch
import triton

from ow_bench import attention_sparse_pv_fragments as fragments
from ow_bench import attention_sparse_pv_model as model


GUARD = 64
ARMS = ("dense", "scalar", "bundled")
SOURCE_FILES = (Path(__file__), Path(fragments.__file__), Path(model.__file__))


class Guarded:
    def __init__(self, values):
        assert values.is_cuda and values.is_contiguous()
        assert values.dtype in (torch.uint8, torch.float32)
        self.sentinel = 0xA5 if values.dtype == torch.uint8 else -12345.0
        self.backing = torch.full(
            (values.numel() + 2 * GUARD,),
            self.sentinel,
            dtype=values.dtype,
            device=values.device,
        )
        self.tensor = self.backing[GUARD:-GUARD].view(values.shape)
        self.tensor.copy_(values)
        self.snapshot = values.clone()

    def check(self, unchanged=True):
        assert bool((self.backing[:GUARD] == self.sentinel).all())
        assert bool((self.backing[-GUARD:] == self.sentinel).all())
        if unchanged:
            torch.testing.assert_close(self.tensor, self.snapshot, atol=0, rtol=0)


def fixture(spec, device):
    row, token, seed, stride = (
        spec[name] for name in ("row", "token", "seed", "stride")
    )
    assert 0 <= row < 16 and 0 <= token < 64 and stride in (128, 256, 512)
    rows = torch.arange(16, device=device)[:, None]
    tokens = torch.arange(64, device=device)[None, :]
    p = ((rows * 5 + tokens * 3 + seed) % 4).float()
    vt = torch.arange(64, device=device)[:, None]
    dims = torch.arange(128, device=device)[None, :]
    v = ((vt * 3 + dims * 7 + seed) % 5 - 2).float()
    if spec["case"] == "zero":
        p.zero_()
    elif spec["case"] == "basis":
        p = ((rows == row) & (tokens == token)).float()
        v = torch.where(vt == token, v, 0.0)
    c = (
        (rows * 17 + torch.arange(64, device=device)[None, :] * 3 + seed) % 29 - 14
    ).float()
    p = p.to(torch.float8_e4m3fn)
    v = v.to(torch.float8_e4m3fn)
    # Poison every unused token-row byte, while retaining a full bounded page.
    page = torch.full((64, stride), 0x7F, dtype=torch.uint8, device=device)
    page[:, :128].copy_(v.view(torch.uint8))
    expected = (
        torch.cat(
            (p[:8].float() @ v[:, :64].float(), p[8:].float() @ v[:, 64:].float()),
            dim=0,
        )
        + c
    )
    if spec["case"] == "zero":
        torch.testing.assert_close(expected, c, atol=0, rtol=0)
    elif spec["case"] == "basis":
        independent = c.clone()
        independent[row] += v[token, (row // 8) * 64 : (row // 8 + 1) * 64].float()
        torch.testing.assert_close(expected, independent, atol=0, rtol=0)
    return dict(p=p.view(torch.uint8).contiguous(), v=page, c=c), expected


def buffers_for(inputs):
    return {name: Guarded(values) for name, values in inputs.items()}


def outputs_for():
    return {
        name: Guarded(
            torch.full((16, 64), -12345.0, dtype=torch.float32, device="cuda")
        )
        for name in ARMS
    }


def launch(inputs, outputs, stride):
    assert (
        inputs["p"].tensor.shape == (16, 64) and inputs["p"].tensor.dtype == torch.uint8
    )
    assert (
        inputs["v"].tensor.shape == (64, stride)
        and inputs["v"].tensor.dtype == torch.uint8
    )
    assert (
        inputs["c"].tensor.shape == (16, 64)
        and inputs["c"].tensor.dtype == torch.float32
    )
    allocations = list(inputs.values()) + list(outputs.values())
    pointers = []
    for buffer in allocations:
        assert buffer.backing.is_cuda and buffer.backing.is_contiguous()
        assert buffer.tensor.is_contiguous()
        assert buffer.backing.numel() == buffer.tensor.numel() + 2 * GUARD
        assert buffer.tensor.storage_offset() == GUARD
        pointers.append(buffer.backing.data_ptr())
    assert len(set(pointers)) == len(pointers)
    p = inputs["p"].tensor.view(torch.float8_e4m3fn)
    value = inputs["v"].tensor[:, :128].view(torch.float8_e4m3fn)
    assert value.stride() == (stride, 1)
    assert value.data_ptr() == inputs["v"].tensor.data_ptr()
    assert p.data_ptr() == inputs["p"].tensor.data_ptr()
    compiled = []
    for name, function in zip(
        ARMS,
        (fragments.dense_pv, fragments.scalar_sparse_pv, fragments.bundled_sparse_pv),
    ):
        output = outputs[name].tensor
        assert output.shape == (16, 64) and output.dtype == torch.float32
        compiled.append(
            function[(1,)](
                p,
                value,
                inputs["c"].tensor,
                output,
                STRIDE_BYTES=stride,
                num_warps=1,
                num_stages=3,
            )
        )
    return compiled


def compiler_records(compiled, directory):
    directory.mkdir(exist_ok=True)
    records = []
    for name, kernel in zip(ARMS, compiled):
        assembly = kernel.asm["amdgcn"]
        opcode = (
            "v_wmma_f32_16x16x64_fp8_fp8"
            if name == "dense"
            else "v_swmmac_f32_16x16x128_fp8_fp8"
        )
        sites = re.findall(r"^\s*" + opcode + r"\s+.*$", assembly, re.M)
        assert len(sites) == (8 if name == "dense" else 4)
        assert re.findall(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", assembly) == [
            "0"
        ]
        assert kernel.metadata.num_warps == 1 and kernel.metadata.shared <= 4096
        if name != "dense":
            verify_waits(assembly, name)
        artifacts = {}
        for suffix in ("ttgir", "llir", "amdgcn"):
            path = directory / (name + "." + suffix)
            path.write_text(kernel.asm[suffix])
            artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(
            dict(
                name=name,
                opcode=opcode,
                sites=[site.strip() for site in sites],
                private_bytes=0,
                num_warps=1,
                lds_bytes=kernel.metadata.shared,
                vgpr=[
                    int(x)
                    for x in re.findall(r"\.amdhsa_next_free_vgpr\s+(\d+)", assembly)
                ],
                artifacts=artifacts,
            )
        )
    return records


def verify_waits(assembly, name):
    lines = [
        line.strip()
        for line in assembly.splitlines()
        if re.match(r"\s*(?:v_|s_|ds_|global_|flat_)", line)
    ]
    issues = [
        index
        for index, line in enumerate(lines)
        if line.startswith("v_swmmac_f32_16x16x128_fp8_fp8 ")
    ]
    assert len(issues) == 4
    wait = "s_wait_alu depctr_va_vdst(0)"
    if name == "scalar":
        assert all(lines[index + 1] == wait for index in issues)
    else:
        assert issues == list(range(issues[0], issues[0] + 4))
        assert lines[issues[-1] + 1] == wait
        for tile, index in enumerate(issues):
            assert (
                lines[index]
                == f"v_swmmac_f32_16x16x128_fp8_fp8 v[{tile * 8}:{tile * 8 + 7}], v[32:39], v[{40 + tile * 16}:{55 + tile * 16}], v[104:105]"
            )


def checks(inputs, outputs, expected):
    for buffer in inputs.values():
        buffer.check()
    metrics = {}
    for name, output in outputs.items():
        output.check(unchanged=False)
        value = output.tensor
        assert bool(torch.isfinite(value).all()), (name, "nonfinite output")
        metrics[name] = dict(
            max_abs=float((value - expected).abs().max().item()),
            mismatches=int((value != expected).sum().item()),
        )
    return metrics


def save(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n")


def cpu_audit():
    result = model.coordinates()
    count = 0
    for stride in (128, 256, 512):
        for seed in range(6):
            spec = dict(case="coded", row=13, token=49, seed=seed, stride=stride)
            inputs, expected = fixture(spec, "cpu")
            p = inputs["p"].view(torch.float8_e4m3fn).float().tolist()
            v = inputs["v"][:, :128].view(torch.float8_e4m3fn).float().tolist()
            c = inputs["c"].tolist()
            reference = [
                [
                    sum(
                        int(p[row][token]) * int(v[token][(row // 8) * 64 + dim])
                        for token in range(64)
                    )
                    + int(c[row][dim])
                    for dim in range(64)
                ]
                for row in range(16)
            ]
            assert expected.tolist() == reference
            assert inputs["v"].shape == (64, stride)
            assert bool((inputs["v"][:, 128:] == 0x7F).all())
            count += 1024
    for spec in model.inventory(True):
        fixture(spec, "cpu")
    result.update(
        brief="v1 + Amendment1",
        cpu_fixture_audit="pass",
        independent_integer_outputs=count,
        bounded_inventory=model.inventory(True),
        full_inventory_rows=len(model.inventory(False)),
        gpu_executed=False,
        nomination_allowed=False,
        energy_claim=False,
    )
    return result


def native(path, bounded):
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert os.environ.get("TWIN_BUSY") == "0"
    assert triton.__version__.startswith("3.9."), triton.__version__
    arch = torch.cuda.get_device_properties(0).gcnArchName
    assert arch.split(":")[0] == "gfx1250"
    result = dict(
        brief="v1 + Amendment1",
        kind="sparse_pv_unit",
        arch=arch,
        triton=triton.__version__,
        aiter_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE_FILES
        },
        completed=False,
        exact_finite_unit_pass=False,
        diagnostic_only=True,
        nomination_allowed=False,
        full_attention_proven=False,
        general_fp8_accumulation_proven=False,
        energy_claim=False,
        twin_busy=0,
        bounded=bounded,
        compiler_records={},
        rows=[],
    )
    save(path, result)
    graph = inputs = outputs = None
    captured_stride = None
    for spec in model.inventory(bounded):
        print(json.dumps(dict(starting=spec)), flush=True)
        fresh, expected = fixture(spec, "cuda")
        replay = spec["case"] == "content_replay"
        if replay:
            if captured_stride != spec["stride"]:
                inputs, outputs = buffers_for(fresh), outputs_for()
                compiled = launch(inputs, outputs, spec["stride"])
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    launch(inputs, outputs, spec["stride"])
                captured_stride = spec["stride"]
            for name, tensor in fresh.items():
                inputs[name].tensor.copy_(tensor)
                inputs[name].snapshot.copy_(tensor)
            for output in outputs.values():
                output.tensor.fill_(-12345.0)
            graph.replay()
        else:
            inputs, outputs = buffers_for(fresh), outputs_for()
            compiled = launch(inputs, outputs, spec["stride"])
        torch.cuda.synchronize()
        key = str(spec["stride"])
        if key not in result["compiler_records"]:
            result["compiler_records"][key] = compiler_records(
                compiled, path.parent / (path.stem + "_native_s" + key)
            )
        metrics = checks(inputs, outputs, expected)
        result["rows"].append(
            dict(**spec, metrics=metrics, canaries_and_input_immutability_pass=True)
        )
        if any(value["mismatches"] for value in metrics.values()):
            result["failure_witness"] = dict(
                spec=spec,
                p=fresh["p"].view(torch.float8_e4m3fn).float().cpu().tolist(),
                v=fresh["v"][:, :128].view(torch.float8_e4m3fn).float().cpu().tolist(),
                c=fresh["c"].cpu().tolist(),
                expected=expected.cpu().tolist(),
                outputs={
                    name: output.tensor.cpu().tolist()
                    for name, output in outputs.items()
                },
            )
        save(path, result)
        for name, output in outputs.items():
            torch.testing.assert_close(
                output.tensor, expected, atol=0, rtol=0, msg=f"{spec}, arm={name}"
            )
    result.update(
        completed=True,
        exact_finite_unit_pass=True,
        gate_scope="finite integer PV fragment only",
        row_count=len(result["rows"]),
    )
    save(path, result)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "bounded", "full"), required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "cpu":
        result = cpu_audit()
        save(args.json, result)
        print(json.dumps(result))
    else:
        native(args.json, args.mode == "bounded")


if __name__ == "__main__":
    main()
