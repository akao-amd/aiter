"""BRIEF v1 + Amendment1: native sparse QK packing and metadata unit probe.

All tensor allocations are bounded and guarded. Exact finite integer tests
do not establish full-attention rounding, nonfinite equivalence or energy.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import torch
import triton

from ow_bench import attention_sparse_qk_fragments as fragments
from ow_bench import attention_sparse_qk_model as model


GUARD = 32


class Guarded:
    def __init__(self, values):
        assert values.is_cuda and values.is_contiguous()
        self.shape = tuple(values.shape)
        self.sentinel = (
            -12345
            if values.dtype == torch.float32
            else (0xA5 if values.dtype == torch.uint8 else 0x5AA55AA5)
        )
        self.backing = torch.full(
            (values.numel() + 2 * GUARD,),
            self.sentinel,
            dtype=values.dtype,
            device=values.device,
        )
        self.tensor = self.backing[GUARD:-GUARD].view(self.shape)
        self.tensor.copy_(values)
        self.snapshot = values.clone()

    def check(self, unchanged=True):
        assert bool((self.backing[:GUARD] == self.sentinel).all())
        assert bool((self.backing[-GUARD:] == self.sentinel).all())
        if unchanged:
            torch.testing.assert_close(self.tensor, self.snapshot, atol=0, rtol=0)


def packed(matrix, sparse=False, operand_b=False):
    count, width = (32, 8) if sparse else (64, 16)
    element = torch.arange(count, device=matrix.device)[:, None]
    lane = torch.arange(32, device=matrix.device)[None, :]
    index = element % width + (lane // 16) * width + (element // width) * (2 * width)
    raw = matrix.contiguous().view(torch.uint8)
    bytes_ = raw[index, lane % 16] if operand_b else raw[lane % 16, index]
    groups = bytes_.to(torch.int64).view(count // 4, 4, 32)
    result = sum(groups[:, i, :] << (8 * i) for i in range(4))
    return result.to(torch.int32).contiguous()


def raw_accumulator(matrix):
    lane = torch.arange(32, device=matrix.device)[None, :]
    register = torch.arange(8, device=matrix.device)[:, None]
    return matrix[(lane // 16) * 8 + register, lane % 16].contiguous()


def unpack_output(tensor):
    assert tuple(tensor.shape) == (8, 32)
    return tensor.view(8, 2, 16).permute(1, 0, 2).reshape(16, 16)


def fixture(case, row=13, index=49, pair_index=None, device="cuda"):
    rows = torch.arange(16, device=device)[:, None]
    compressed = torch.arange(64, device=device)[None, :]
    pairs = torch.tensor(model.PAIRS, dtype=torch.int64, device=device)
    groups = torch.arange(32, device=device)[None, :]
    which = (
        (rows + pair_index + groups) % len(model.PAIRS)
        if pair_index is not None
        else ((rows // 8) * 5).expand(16, 32)
    )
    # PAIRS[0]=(0,1), PAIRS[5]=(2,3): the two-head case uses these.
    choices = pairs[which, :]
    positions = (compressed // 2) * 4 + choices[rows, compressed // 2, compressed % 2]
    q = (((rows + 1) * (compressed + 3)) % 7 - 3).to(torch.float32)
    if case == "basis":
        q = ((rows == row) & (compressed == index)).to(torch.float32)
    if case == "zero":
        q.zero_()
    a = torch.zeros((16, 128), dtype=torch.float32, device=device)
    a.scatter_(1, positions, q)
    kk = torch.arange(128, device=device)[:, None]
    nn = torch.arange(16, device=device)[None, :]
    b = (((kk + 5) * (nn + 2)) % 7 - 3).to(torch.float32)
    if case == "basis":
        target = int(positions[row, index].item())
        b = ((kk == target) & (nn == 11)).to(torch.float32)
    # B is already in the permuted K order. Original finite QK is unchanged.
    c = ((torch.arange(256, device=device).view(16, 16) % 11) - 5).to(torch.float32)
    a, b = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
    compressed_a = a.float().gather(1, positions).to(torch.float8_e4m3fn)
    metadata = torch.zeros((2, 32), dtype=torch.int64, device=device)
    lane = torch.arange(32, device=device)
    for element in range(32):
        local = element % 8 + (lane // 16) * 8 + (element // 8) * 16
        value = choices[lane % 16, local // 2, local % 2]
        metadata[element // 16] |= value << (2 * (element % 16))
    inputs = {
        "a": a,
        "b": b,
        "c": c,
        "ad": packed(a),
        "ac": packed(compressed_a, sparse=True),
        "br": packed(b, operand_b=True),
        "cr": raw_accumulator(c),
        "metadata": metadata.to(torch.int32).contiguous(),
    }
    expected = a.float() @ b.float() + c
    if case == "basis":
        independent = c.clone()
        independent[row, 11] += 1
        torch.testing.assert_close(expected, independent, atol=0, rtol=0)
    return inputs, expected


def guarded_inputs(inputs):
    # FP8 storage is guarded as bytes; the original typed view keeps its dtype.
    buffers = {}
    for name, tensor in inputs.items():
        if tensor.dtype == torch.float8_e4m3fn:
            # Keep captured typed pointers on the original guarded byte allocation.
            guard = Guarded(tensor.view(torch.uint8))
        else:
            guard = Guarded(tensor)
        buffers[name] = guard
    return buffers


def input_tensor(buffers, name):
    tensor = buffers[name].tensor
    return tensor.view(torch.float8_e4m3fn) if name in ("a", "b") else tensor


def launch(buffers, outputs):
    for name, size, dtype in (
        ("ad", 512, torch.int32),
        ("ac", 256, torch.int32),
        ("br", 512, torch.int32),
        ("cr", 256, torch.float32),
        ("metadata", 64, torch.int32),
    ):
        tensor = input_tensor(buffers, name)
        assert (
            tensor.is_contiguous() and tensor.numel() == size and tensor.dtype == dtype
        )
    for name, shape, dtype in (
        ("a", (16, 128), torch.float8_e4m3fn),
        ("b", (128, 16), torch.float8_e4m3fn),
        ("c", (16, 16), torch.float32),
    ):
        tensor = input_tensor(buffers, name)
        assert tensor.is_cuda and tensor.is_contiguous()
        assert tuple(tensor.shape) == shape and tensor.dtype == dtype
    for name, shape in (("dense", (8, 32)), ("typed", (16, 16)), ("sparse", (8, 32))):
        tensor = outputs[name].tensor
        assert tensor.is_cuda and tensor.is_contiguous()
        assert tuple(tensor.shape) == shape and tensor.dtype == torch.float32
    pointers = [
        item.backing.data_ptr()
        for item in list(buffers.values()) + list(outputs.values())
    ]
    assert len(set(pointers)) == len(pointers)
    compiled = [
        fragments.raw_dense[(1,)](
            input_tensor(buffers, "ad"),
            input_tensor(buffers, "br"),
            input_tensor(buffers, "cr"),
            outputs["dense"].tensor,
            num_warps=1,
            num_stages=1,
        ),
        fragments.typed_dense[(1,)](
            input_tensor(buffers, "a"),
            input_tensor(buffers, "b"),
            input_tensor(buffers, "c"),
            outputs["typed"].tensor,
            num_warps=1,
            num_stages=1,
        ),
        fragments.raw_sparse[(1,)](
            input_tensor(buffers, "ac"),
            input_tensor(buffers, "br"),
            input_tensor(buffers, "cr"),
            input_tensor(buffers, "metadata"),
            outputs["sparse"].tensor,
            num_warps=1,
            num_stages=1,
        ),
    ]
    return compiled


def output_buffers():
    return {
        name: Guarded(torch.full(shape, -12345, dtype=torch.float32, device="cuda"))
        for name, shape in (
            ("dense", (8, 32)),
            ("typed", (16, 16)),
            ("sparse", (8, 32)),
        )
    }


def compiler_records(kernels, directory):
    directory.mkdir(exist_ok=True)
    records = []
    for name, kernel, opcode in zip(
        ("dense", "typed", "sparse"),
        kernels,
        (
            "v_wmma_f32_16x16x128_fp8_fp8",
            "v_wmma_f32_16x16x128_fp8_fp8",
            "v_swmmac_f32_16x16x128_fp8_fp8",
        ),
    ):
        asm = kernel.asm["amdgcn"]
        sites = re.findall(r"^\s*" + opcode + r"\s+.*$", asm, re.M)
        private = [
            int(x)
            for x in re.findall(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", asm)
        ]
        assert len(sites) == 1 and private == [0], (name, sites, private)
        assert kernel.metadata.num_warps == 1
        artifacts = {}
        for suffix in ("ttgir", "llir", "amdgcn"):
            text = kernel.asm[suffix]
            target = directory / f"{name}.{suffix}"
            target.write_text(text)
            artifacts[target.name] = hashlib.sha256(text.encode()).hexdigest()
        records.append(
            {
                "name": name,
                "opcode": opcode,
                "site": sites[0].strip(),
                "private_bytes": private,
                "num_warps": kernel.metadata.num_warps,
                "lds_bytes": kernel.metadata.shared,
                "vgpr": [
                    int(x) for x in re.findall(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm)
                ],
                "assembly_sha256": hashlib.sha256(asm.encode()).hexdigest(),
                "artifacts": artifacts,
            }
        )
    return records


def checks(buffers, outputs, expected):
    for buffer in buffers.values():
        buffer.check()
    for output in outputs.values():
        output.check(unchanged=False)
    values = {
        name: output.tensor if name == "typed" else unpack_output(output.tensor)
        for name, output in outputs.items()
    }
    metrics = {}
    for name, value in values.items():
        assert bool(torch.isfinite(value).all()), (name, "nonfinite output")
        metrics[name] = {
            "max_abs": float((value - expected).abs().max().item()),
            "mismatches": int((value != expected).sum().item()),
        }
    return metrics, values


def save(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n")


def cpu_transport_audit():
    result = model.audit()
    checked = 0
    for pair in (None, 0, 1, 2, 3, 4, 5):
        inputs, expected = fixture("coded", pair_index=pair, device="cpu")
        a = inputs["a"].view(torch.uint8).tolist()
        b = inputs["b"].view(torch.uint8).tolist()
        for lane in range(32):
            row = lane % 16

            def positions(group):
                return (
                    model.PAIRS[(row + pair + group) % 6]
                    if pair is not None
                    else ((0, 1) if row < 8 else (2, 3))
                )

            for r in range(16):
                ks = [model.dense_k(lane, r * 4 + e) for e in range(4)]
                assert int(inputs["ad"][r, lane]) == model.pack_bytes(
                    [a[row][k] for k in ks]
                )
                assert int(inputs["br"][r, lane]) == model.pack_bytes(
                    [b[k][row] for k in ks]
                )
                checked += 2
            for r in range(8):
                cs = [model.compressed_k(lane, r * 4 + e) for e in range(4)]
                ks = [(c // 2) * 4 + positions(c // 2)[c % 2] for c in cs]
                assert int(inputs["ac"][r, lane]) == model.pack_bytes(
                    [a[row][k] for k in ks]
                )
                rr, cc = model.output_coord(lane, r)
                assert float(inputs["cr"][r, lane]) == float(inputs["c"][rr, cc])
                checked += 2
            words = [0, 0]
            for e in range(32):
                c = model.compressed_k(lane, e)
                words[e // 16] |= positions(c // 2)[c % 2] << (2 * (e % 16))
            for r in range(2):
                signed = words[r] if words[r] < 2**31 else words[r] - 2**32
                assert int(inputs["metadata"][r, lane]) == signed
                checked += 1
        # Independent integer product also checks all untouched zero positions.
        aa, bb, cc = (
            inputs["a"].float().tolist(),
            inputs["b"].float().tolist(),
            inputs["c"].tolist(),
        )
        reference = [
            [
                sum(int(aa[r][k]) * int(bb[k][n]) for k in range(128)) + int(cc[r][n])
                for n in range(16)
            ]
            for r in range(16)
        ]
        assert expected.tolist() == reference
        torch.testing.assert_close(
            unpack_output(raw_accumulator(expected)), expected, atol=0, rtol=0
        )
    result.update(
        cpu_transport="pass",
        packed_words_checked=checked,
        integer_product_entries=7 * 256,
    )
    return result


def native(path, bounded):
    assert torch.cuda.is_available()
    assert triton.__version__.startswith("3.9."), triton.__version__
    arch = torch.cuda.get_device_properties(0).gcnArchName
    assert arch.split(":")[0] == "gfx1250", arch
    result = {
        "brief": "v1 + Amendment1",
        "kind": "sparse_qk_unit",
        "arch": arch,
        "triton": triton.__version__,
        "aiter_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "completed": False,
        "diagnostic_only": True,
        "nomination_allowed": False,
        "full_attention_proven": False,
        "energy_claim": False,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(fragments.__file__), Path(model.__file__))
        },
        "rows": [],
    }
    specs = [("zero", 13, 49, None), ("basis", 13, 49, None)]
    if not bounded:
        specs += [
            ("basis", row, index, None) for row in range(16) for index in range(64)
        ]
        specs += [("coded", 13, 49, pair) for pair in range(6)]
    for case, row, index, pair in specs:
        inputs, expected = fixture(case, row, index, pair)
        buffers, outputs = guarded_inputs(inputs), output_buffers()
        kernels = launch(buffers, outputs)
        torch.cuda.synchronize()
        if not result.get("compiler_records"):
            result["compiler_records"] = compiler_records(
                kernels, path.parent / (path.stem + "_native")
            )
        metrics, values = checks(buffers, outputs, expected)
        result["rows"].append(
            {
                "case": case,
                "row": row,
                "index": index,
                "pair_offset": pair,
                "metrics": metrics,
            }
        )
        if any(m["mismatches"] for m in metrics.values()):
            result["failure_witness"] = {
                "inputs": {
                    name: (
                        tensor.float().cpu().tolist()
                        if tensor.dtype == torch.float8_e4m3fn
                        else tensor.cpu().tolist()
                    )
                    for name, tensor in inputs.items()
                },
                "expected": expected.cpu().tolist(),
                "outputs": {
                    name: tensor.cpu().tolist() for name, tensor in values.items()
                },
            }
        save(path, result)
        for name, value in values.items():
            torch.testing.assert_close(
                value,
                expected,
                atol=0,
                rtol=0,
                msg=f"{case}, row={row}, index={index}, pair={pair}, {name}",
            )
    if not bounded:
        # Reuse exactly the captured allocations and change their finite contents.
        inputs, expected = fixture("coded", pair_index=0)
        buffers, outputs = guarded_inputs(inputs), output_buffers()
        launch(buffers, outputs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(buffers, outputs)
        for pair in (0, 3, 1):
            fresh, expected = fixture("coded", pair_index=pair)
            for name, tensor in fresh.items():
                source = tensor.view(torch.uint8) if name in ("a", "b") else tensor
                buffers[name].tensor.copy_(source)
                buffers[name].snapshot.copy_(source)
            for output in outputs.values():
                output.tensor.fill_(-12345)
            graph.replay()
            torch.cuda.synchronize()
            metrics, values = checks(buffers, outputs, expected)
            result["rows"].append(
                {"case": "content_replay", "pair_offset": pair, "metrics": metrics}
            )
            save(path, result)
            for name, value in values.items():
                torch.testing.assert_close(
                    value, expected, atol=0, rtol=0, msg=f"replay {pair}, {name}"
                )
    result.update(
        completed=True,
        exact_finite_unit_pass=True,
        native_metadata_proven_for_tested_patterns=True,
        gate_scope="finite integer primitive only",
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
        result = cpu_transport_audit()
        save(args.json, result)
        print(json.dumps(result))
    else:
        native(args.json, args.mode == "bounded")


if __name__ == "__main__":
    main()
