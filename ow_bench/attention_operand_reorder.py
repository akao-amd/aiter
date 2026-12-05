"""BRIEF.md v1 + Amendment1: wider KV loads with fixed width8 attention math."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch

from ow_bench import attention_register_kv as baseline
from ow_bench.attention_bench_utils import measure, schedule
from ow_bench.power_sample import PowerSampler


VARIANTS = ("register-kv", "k-wide", "v-wide", "kv-wide")
TIMING_NAMES = ("stock-control", *VARIANTS)
FORMATS = ((False, 4), (True, 2), (True, 3), (True, 4), (True, 5))
ORIGINAL_STEER = baseline.steer


class LoadAudit:
    def __init__(self, kernel, variant, observed):
        self.kernel, self.variant, self.observed = kernel, variant, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kwargs):
            assert kwargs["K_WIDTH"] == 8
            assert kwargs["K_LOAD_WIDTH"] in (8, 16)
            assert kwargs["V_LOAD_WIDTH"] in (8, 16)
            assert kwargs["segm_output_ptr"].dtype == torch.float32
            before = len(self.observed.get("producer", []))
            result = launch(**kwargs)
            assert len(self.observed["producer"]) == before + 1
            self.observed["producer"][-1].update(
                variant=self.variant,
                k_load_width=kwargs["K_LOAD_WIDTH"],
                v_load_width=kwargs["V_LOAD_WIDTH"],
                scratch_dtype=str(kwargs["segm_output_ptr"].dtype),
                scratch_shape=list(kwargs["segm_output_ptr"].shape),
                shuffled=kwargs["SHUFFLED"],
                early_v=kwargs["EARLY_V"],
            )
            return result

        return audited


@contextmanager
def steer(ua, variant, observed):
    assert variant in ("stock", "stock-control", *VARIANTS)
    register = variant in VARIANTS
    with ORIGINAL_STEER(ua, register, observed):
        if not register:
            yield
            return
        loader = ua.get_unified_attention_config

        def config(op, params, backend="triton", **kwargs):
            selected = loader(op, params, backend=backend, **kwargs)
            if op == "attn_decode_2h_register_kv":
                row = selected["LOAD_VARIANTS"][variant]
                assert set(row) == {"K_LOAD_WIDTH", "V_LOAD_WIDTH"}
                selected.update(row)
                observed.setdefault("configs", {})[backend + ":" + op] = selected.copy()
            return selected

        with patch.object(ua, "get_unified_attention_config", config), patch.object(
            ua,
            "kernel_unified_attention_decode_2h_register_kv",
            LoadAudit(
                ua.kernel_unified_attention_decode_2h_register_kv, variant, observed
            ),
        ):
            yield


@contextmanager
def route_baseline(variant):
    def routed(ua, register, observed):
        return steer(ua, variant if register else "stock", observed)

    with patch.object(baseline, "steer", routed):
        yield


def partial_parity(ua, fixture, variant):
    baseline.prelaunch_guard(fixture)
    slots, live = fixture["call"]["seqused_k"].numel(), fixture["live"]
    split = 2 if slots == 168 else 8
    # Every served segment must be live before comparing uninitialized scratch.
    for length in fixture["lengths"]:
        tiles = (length + 63) // 64
        assert tiles > ((tiles + split - 1) // split) * (split - 1)
    partials, observations = [], {}
    for selected in ("stock", variant):
        observed = {}
        with steer(ua, selected, observed):
            partials.append(
                ua.unified_attention(
                    **baseline.kwargs_for(fixture, selected in VARIANTS, partial=True)
                )
            )
        assert observed.get("producer") and not observed.get("reduce")
        observations[selected] = observed
    assert len(partials[0]) == len(partials[1]) == 3
    records = {}
    for name, shape, candidate, reference in zip(
        ("acc", "max", "sum"),
        ((live, 32, split, 64), (live, 32, split), (live, 32, split)),
        partials[1],
        partials[0],
    ):
        assert tuple(candidate.shape) == tuple(reference.shape) == shape
        assert candidate.dtype == reference.dtype == torch.float32
        assert bool(torch.isfinite(candidate).all() & torch.isfinite(reference).all())
        difference = candidate - reference
        rms = difference.square().mean().sqrt().item()
        denominator = reference.square().mean().sqrt().item()
        relative = rms / max(denominator, 1e-30)
        assert math.isfinite(relative) and relative <= 0.002, (variant, name, relative)
        records[name] = dict(
            relative_rms=relative,
            rms=rms,
            reference_rms=denominator,
            max_abs=difference.abs().max().item(),
            exact_fraction=(candidate == reference).float().mean().item(),
            elements=candidate.numel(),
        )
    return dict(comparisons=records, launch_audits=observations)


def validate(ua, fixture, variant, *, served=False):
    with route_baseline(variant):
        record = baseline.validate_fixture(ua, fixture)
    if served:
        record["partials"] = partial_parity(ua, fixture, variant)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--power-jsonl", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--calls", type=int, default=18)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--sample-seconds", type=float, default=2.0)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "Requires a controller-scheduled 1x lane"
    assert (args.rounds, args.calls, args.repeats, args.sample_seconds) == (
        2,
        18,
        6,
        2.0,
    )
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250"
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(
        brief="v1",
        amendment=1,
        completed=False,
        gpu=os.environ["HIP_VISIBLE_DEVICES"],
        twin_busy=int(os.environ.get("OW_TWIN_BUSY", "0")),
        aiter_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        correctness=[],
        blocks=[],
        idle=[],
    )
    assert result["twin_busy"] == 0

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    def record_validation(fixture, variant, **identity):
        result["active_correctness_case"] = dict(variant=variant, **identity)
        save()
        print(
            json.dumps(dict(status="validating", variant=variant, **identity)),
            flush=True,
        )
        try:
            record = validate(
                ua, fixture, variant, served=identity.get("served", False)
            )
        except Exception as error:
            result["failed_correctness_case"] = dict(
                variant=variant,
                **identity,
                error_type=type(error).__name__,
                error=str(error)
            )
            save()
            raise
        record.update(variant=variant, **identity)
        result["correctness"].append(record)
        result.pop("active_correctness_case")
        save()

    save()
    with torch.no_grad(), PowerSampler(args.power_jsonl):
        for dtype in (torch.int32, torch.int64):
            for fp8, shift in FORMATS:
                for sinks in (False, True):
                    fixture = baseline.make_fixture(
                        168,
                        8,
                        2049,
                        edges=True,
                        sinks=sinks,
                        dtype=dtype,
                        output_fp8=fp8,
                        output_shift=shift,
                    )
                    initial_lengths = list(fixture["lengths"])
                    for variant in VARIANTS:
                        baseline.publish_lengths(fixture, initial_lengths)
                        record_validation(
                            fixture,
                            variant,
                            edge=True,
                            output_fp8=fp8,
                            output_shift=shift,
                            sinks=sinks,
                            seq_lens_dtype=str(dtype),
                        )
                    del fixture
        for point, slots, live, context in (
            ("tp2-32k", 168, 168, 32768),
            ("tp2-128k", 48, 44, 131072),
        ):
            for fp8, shift in FORMATS:
                fixture = baseline.make_fixture(
                    slots, live, context, output_fp8=fp8, output_shift=shift
                )
                for variant in VARIANTS:
                    record_validation(
                        fixture,
                        variant,
                        served=True,
                        point=point,
                        output_fp8=fp8,
                        output_shift=shift,
                    )
                del fixture
        for point, slots, live, context in (
            ("tp2-32k", 168, 168, 32768),
            ("tp2-128k", 48, 44, 131072),
        ):
            fixture = baseline.make_fixture(
                slots, live, context, output_fp8=True, output_shift=4
            )
            controls = {}
            for variant in ("stock", *TIMING_NAMES):
                with route_baseline(variant):
                    controls[variant] = baseline.timed_graph(
                        ua, fixture, variant in VARIANTS, args.calls
                    )

            def idle(after=False):
                start = time.time()
                time.sleep(8)
                result["idle"].append(
                    dict(
                        point=point,
                        output_fp8=True,
                        after=after,
                        start_epoch_s=start,
                        end_epoch_s=time.time(),
                    )
                )

            idle()
            for round_id, name, phase in schedule(TIMING_NAMES, args.rounds):
                selected = name if phase == "candidate" else "stock"
                baseline.prelaunch_guard(fixture)
                timing = measure(
                    controls[selected]["graph"],
                    args.calls,
                    args.repeats,
                    args.sample_seconds,
                )
                reference = torch.empty_like(fixture["call"]["out"])
                with steer(ua, "stock", {}):
                    ua.unified_attention(
                        **baseline.kwargs_for(fixture, False, out=reference)
                    )
                gate = baseline.parity(
                    controls[selected]["output"], reference, fp8=True
                )
                result["blocks"].append(
                    dict(
                        point=point,
                        output_fp8=True,
                        output_shift=4,
                        round=round_id,
                        candidate=name,
                        phase=phase,
                        selected=selected,
                        timing=timing,
                        output_gate=gate,
                        audit=controls[selected]["audit"],
                    )
                )
                save()
            idle(after=True)
            del controls, fixture
            torch.cuda.synchronize()
    assert len(result["correctness"]) == 120 and len(result["blocks"]) == 60
    result["completed"] = True
    save()
    print(
        json.dumps(dict(status="pass", correctness=120, blocks=60, completed=True)),
        flush=True,
    )


if __name__ == "__main__":
    main()
