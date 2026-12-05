"""BRIEF.md v1 + Amendment1: bounded REQ26 exactness failure diagnosis.

No timing or energy arms. Differences are evidence of a failed numerical
gate, never accepted using a larger tolerance. Production/producer unchanged.
"""

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess

import torch

from ow_bench import attention_page_layout_fixture as fm
from ow_bench import attention_rescale_pair as screen

PARENT = "f39f3323677d72c881b92d654926dbbfc9a7fd49"
REPEATS = 2
PARTIALS = ("accumulator", "maximum", "expsum")


def scalar(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


def bits(value):
    assert value.dtype in (torch.float32, torch.bfloat16)
    integer = torch.int32 if value.dtype == torch.float32 else torch.int16
    width = 32 if value.dtype == torch.float32 else 16
    return value.contiguous().view(integer).to(torch.int64) & ((1 << width) - 1)


def compare(actual, expected, row_coordinates):
    """Coordinates identify only active rows/segments copied by the fixture."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.ndim >= 1 and actual.numel() > 0
    assert len(row_coordinates) == actual.shape[0]
    actual, expected = actual.detach().cpu(), expected.detach().cpu()
    a_bits, b_bits = bits(actual), bits(expected)
    mismatch = a_bits != b_bits
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    a, b = actual.float(), expected.float()
    delta = (a - b)[finite]
    width = actual.element_size() * 8
    sign = 1 << (width - 1)

    def ordered(raw):
        return torch.where(raw & sign != 0, sign - (raw & (sign - 1)), sign + raw)

    ulp = (ordered(a_bits) - ordered(b_bits)).abs()
    where = mismatch.nonzero().tolist()
    witnesses = []
    for index in where[:16]:
        coordinate = list(row_coordinates[index[0]]) + index[1:]
        ix = tuple(index)
        witnesses.append(
            dict(
                coordinate=coordinate,
                actual=scalar(a[ix]),
                expected=scalar(b[ix]),
                actual_bits=f"0x{int(a_bits[ix]):0{width // 4}x}",
                expected_bits=f"0x{int(b_bits[ix]):0{width // 4}x}",
                finite=bool(finite[ix]),
                ulp=int(ulp[ix]) if bool(finite[ix]) else None,
            )
        )
    assert len(where) == int(mismatch.sum())
    return dict(
        dtype=str(actual.dtype),
        shape=list(actual.shape),
        elements=actual.numel(),
        bytes_exact=not where,
        mismatched_elements=len(where),
        numeric_mismatches=int(((a != b) & finite).sum()),
        signed_zero_mismatches=int((mismatch & (a == 0) & (b == 0)).sum()),
        actual_nonfinite=int((~torch.isfinite(actual)).sum()),
        expected_nonfinite=int((~torch.isfinite(expected)).sum()),
        finite_pairs=int(finite.sum()),
        max_abs_finite=float(delta.abs().max()) if delta.numel() else None,
        rms_finite=float(delta.square().mean().sqrt()) if delta.numel() else None,
        max_ulp_finite=int(ulp[finite].max()) if bool(finite.any()) else None,
        actual_sha256=hashlib.sha256(
            actual.view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
        expected_sha256=hashlib.sha256(
            expected.view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
        witnesses=witnesses,
    )


def cpu_check():
    cases = []
    for dtype in (torch.float32, torch.bfloat16):
        expected = torch.tensor([[0.0, 1.0], [2.0, float("nan")]], dtype=dtype)
        for mutation in ("none", "zero-sign", "one-ulp", "nonfinite"):
            actual = expected.clone()
            if mutation == "zero-sign":
                actual[0, 0] = -0.0
            elif mutation == "one-ulp":
                integer = torch.int32 if dtype == torch.float32 else torch.int16
                actual.view(integer)[0, 1] += 1
            elif mutation == "nonfinite":
                actual[1, 0] = float("inf")
            result = compare(actual, expected, [(3, 0), (7, 1)])
            assert result["bytes_exact"] is (mutation == "none")
            assert result["mismatched_elements"] == int(mutation != "none")
            assert result["signed_zero_mismatches"] == int(mutation == "zero-sign")
            if mutation == "one-ulp":
                assert result["witnesses"][0]["coordinate"] == [3, 0, 1]
                assert result["max_ulp_finite"] == 1
            json.dumps(result, allow_nan=False)
            cases.append(dict(dtype=str(dtype), mutation=mutation, result=result))
    fixture = {
        "spec": fm.Spec("cpu-poison", 168, 2, 65, 65, 16),
        "call": {"seqused_k": torch.tensor([65, 1] + [0] * 166)},
    }
    tensors = [
        torch.full((168, 32, 2, 64), float("nan")),
        torch.full((168, 32, 2), float("nan")),
        torch.full((168, 32, 2), float("nan")),
    ]
    for value in tensors:
        value[0, :, 0] = 1
        value[0, :, 1] = 2
        value[1, :, 0] = 3
    snapshots = screen.snapshot_partials(fixture, [tensors])
    assert [s.shape[0] for s in snapshots] == [3] * 3
    assert all(bool(torch.isfinite(s).all()) for s in snapshots)
    assert compare(snapshots[0], snapshots[0], [(0, 0), (0, 1), (1, 0)])["bytes_exact"]
    print(
        json.dumps(
            dict(
                brief="v1",
                amendment=1,
                cpu_cases=len(cases),
                poison_mask_pass=True,
                cases=cases,
            ),
            allow_nan=False,
        )
    )


def diagnose():
    assert torch.cuda.is_available()
    assert not torch.cuda.is_current_stream_capturing()
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    spec = next(s for s in fm.edge_specs() if s.name == "edge-strided")
    fixture = fm.make_fixture(spec, fmt="bf16")
    call = fixture["call"]
    lengths = call["seqused_k"]
    segment = torch.arange(spec.split, device=lengths.device)
    span = (lengths + spec.split * 64 - 1) // (spec.split * 64)
    active_segments = segment[None, :] * span[:, None] * 64 < lengths[:, None]
    partial_coordinates = active_segments.nonzero().cpu().tolist()
    active = lengths > 0
    active_coordinates = active.nonzero().cpu().tolist()
    empty_coordinates = (~active).nonzero().cpu().tolist()
    snapshots, audits = {}, []
    for selected in screen.VARIANTS:
        snapshots[selected] = []
        for repeat in range(REPEATS):
            fm.prelaunch(fixture)
            refs, records = [], []
            with screen.steer(ua, selected, [fixture], records, refs):
                ua.unified_attention(**call)
            torch.cuda.synchronize()
            snapshots[selected].append(
                (call["out"].clone(), screen.snapshot_partials(fixture, refs))
            )
            assert [r["role"] for r in records] == [selected, "reduce"]
            audits.append(dict(selected=selected, repeat=repeat, records=records))
    reference_output, reference_partials = snapshots["stock"][0]
    comparisons = []
    for selected in screen.VARIANTS:
        for repeat, (output, partials) in enumerate(snapshots[selected]):
            assert len(partials) == len(reference_partials) == 3
            fields = {
                name: compare(actual, expected, partial_coordinates)
                for name, actual, expected in zip(
                    PARTIALS, partials, reference_partials
                )
            }
            fields["active_output"] = compare(
                output[active], reference_output[active], active_coordinates
            )
            fields["empty_output"] = compare(
                output[~active], reference_output[~active], empty_coordinates
            )
            exact = all(v["bytes_exact"] for v in fields.values())
            finite = all(
                fields[n]["actual_nonfinite"] == 0 for n in (*PARTIALS, "active_output")
            )
            comparisons.append(
                dict(
                    selected=selected,
                    repeat=repeat,
                    exact_gate_passed=exact and finite,
                    fields=fields,
                )
            )
    fm.prelaunch(fixture)
    return dict(
        brief="v1",
        amendment=1,
        completed=True,
        diagnostic_only=True,
        numerical_bounds_changed=False,
        nomination_allowed=False,
        energy_arms=0,
        parent_pin=PARENT,
        aiter_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        kernel_sha256=hashlib.sha256(
            Path(screen.__file__)
            .with_name("attention_rescale_pair_kernel.py")
            .read_bytes()
        ).hexdigest(),
        spec=asdict(spec),
        lengths=lengths.cpu().tolist(),
        partial_coordinates=partial_coordinates,
        active_coordinates=active_coordinates,
        empty_coordinates=empty_coordinates,
        repeat_count=REPEATS,
        comparisons=comparisons,
        launch_audits=audits,
        guards_intact=True,
        qualification="Bounded eager failure reproduction only. A completed diagnostic is not a passed exactness gate; no timing, energy or serving nomination.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
        return
    assert args.json is not None
    result = diagnose()
    args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                not in (
                    "comparisons",
                    "launch_audits",
                    "lengths",
                    "partial_coordinates",
                    "active_coordinates",
                    "empty_coordinates",
                )
            },
            allow_nan=False,
        )
    )
    for r in result["comparisons"]:
        print(
            json.dumps(
                dict(
                    selected=r["selected"],
                    repeat=r["repeat"],
                    exact_gate_passed=r["exact_gate_passed"],
                    mismatches={
                        k: v["mismatched_elements"] for k, v in r["fields"].items()
                    },
                )
            )
        )


if __name__ == "__main__":
    main()
