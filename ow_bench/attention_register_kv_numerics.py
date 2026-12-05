"""BRIEF.md v1 + Amendment1: isolate REQ14 numerics; never time or nominate.

The 0.2% output RMS bound is unchanged. Keep diagnostic rows after a failed
comparison so the producer's partials and operand-width controls can explain it.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from ow_bench import attention_decode_sweep as sweep
from ow_bench.attention_register_kv import (
    kwargs_for,
    make_fixture,
    prelaunch_guard,
    publish_lengths,
)

VARIANTS = (
    dict(name="stock-st3", register=False, stages=3),
    dict(name="stock-st1", register=False, stages=1),
    dict(name="register-kw16", register=True, width=16),
    dict(name="register-kw8", register=True, width=8),
)


def metric(actual, reference, *, output=False, fp8=False):
    a, b = actual.float(), reference.float()
    assert a.shape == b.shape and a.numel() > 0
    assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
    delta = a - b
    rms = delta.square().mean().sqrt().item()
    norm = b.square().mean().sqrt().item()
    relative = rms / max(norm, 1e-30)
    assert math.isfinite(relative)
    result = dict(
        elements=a.numel(),
        rms=rms,
        reference_rms=norm,
        relative_rms=relative,
        max_abs=delta.abs().max().item(),
        exact_fraction=(a == b).float().mean().item(),
    )
    if output:
        result["fixed_rms_gate_passed"] = relative <= 0.002
        result["pointwise_gate_passed"] = fp8 or bool(
            torch.isclose(a, b, atol=0.015, rtol=0.01).all()
        )
        result["output_gate_passed"] = (
            result["fixed_rms_gate_passed"] and result["pointwise_gate_passed"]
        )
    return result


@contextmanager
def steer(ua, variant, observed):
    loader = ua.get_unified_attention_config

    def config(op, params, backend="triton", **kwargs):
        selected = dict(loader(op, params, backend=backend, **kwargs))
        if op == "attn_decode_2h" and not variant["register"]:
            selected["num_stages"] = variant["stages"]
        if op == "attn_decode_2h_register_kv" and variant["register"]:
            selected["K_WIDTH"] = variant["width"]
        observed.setdefault("configs", {})[backend + ":" + op] = selected
        return selected

    class Audit:
        def __init__(self, kernel, register):
            self.kernel, self.register = kernel, register

        def __getitem__(self, grid):
            launch = self.kernel[grid]

            def checked(**kwargs):
                assert self.register == variant["register"]
                assert grid[0] == 2 and kwargs["NUM_SEGMENTS_PER_SEQ"] in (2, 8)
                if self.register:
                    assert kwargs["K_WIDTH"] == variant["width"]
                else:
                    assert kwargs["num_stages"] == variant["stages"]
                observed.setdefault("producer", []).append(
                    dict(
                        grid=list(grid),
                        register=self.register,
                        stages=kwargs["num_stages"],
                        width=kwargs.get("K_WIDTH", 8),
                        segments=kwargs["NUM_SEGMENTS_PER_SEQ"],
                        seq_lens_dtype=str(kwargs["seq_lens_ptr"].dtype),
                    )
                )
                return launch(**kwargs)

            return checked

    with patch.object(ua, "_UA_REGISTER_KV", variant["register"]), patch.object(
        ua, "_UA_PRIMARY_DECODE_SPLIT", True
    ), patch.object(ua, "get_unified_attention_config", config), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        Audit(ua.kernel_unified_attention_decode_2h, False),
    ), patch.object(
        ua,
        "kernel_unified_attention_decode_2h_register_kv",
        Audit(ua.kernel_unified_attention_decode_2h_register_kv, True),
    ):
        yield


def valid_partials(fixture, partials):
    output, maximum, expsum = partials
    assert output.ndim == 4 and maximum.shape == expsum.shape == output.shape[:-1]
    split = output.shape[2]
    lengths = fixture["call"]["seqused_k"][: output.shape[0]].to(torch.int64)
    tiles_per_segment = (lengths + split * 64 - 1) // (split * 64)
    first_token = torch.arange(split, device=lengths.device)[None, :] * (
        tiles_per_segment[:, None] * 64
    )
    active = first_token < lengths[:, None]
    mask = active[:, None, :].expand_as(maximum)
    return output[mask], maximum[mask], expsum[mask]


def collect(ua, fixture):
    samples = {}
    for variant in VARIANTS:
        observed = {}
        with steer(ua, variant, observed):
            partials = ua.unified_attention(
                **kwargs_for(fixture, variant["register"], partial=True)
            )
        assert observed.get("producer")
        partials = valid_partials(fixture, partials)
        outputs = {}
        for shift in (None, 2, 3, 4, 5):
            dtype = torch.bfloat16 if shift is None else torch.float8_e4m3fn
            out = torch.empty(fixture["call"]["out"].shape, dtype=dtype, device="cuda")
            call = kwargs_for(fixture, variant["register"], out=out)
            if shift is not None:
                call["output_scale"] = fixture["call"]["v_descale"] * (2.0**-shift)
            with steer(ua, variant, observed):
                ua.unified_attention(**call)
            outputs[str(shift)] = out
        samples[variant["name"]] = (partials, outputs, observed)
    reference_partials, reference_outputs, _ = samples["stock-st3"]
    result = []
    for name, (partials, outputs, observed) in samples.items():
        result.append(
            dict(
                variant=name,
                partial_acc=metric(partials[0], reference_partials[0]),
                partial_max=metric(partials[1], reference_partials[1]),
                partial_expsum=metric(partials[2], reference_partials[2]),
                output={
                    shift: metric(
                        out, reference_outputs[shift], output=True, fp8=shift != "None"
                    )
                    for shift, out in outputs.items()
                },
                audit=observed,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    assert not args.json.exists(), "Use a fresh diagnostics output path"
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250" and os.environ.get("OW_TWIN_BUSY", "0") == "0"
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(
        brief="v1",
        amendment=1,
        completed=False,
        diagnostic_only=True,
        nomination_allowed=False,
        fixed_rms_bound=0.002,
        aiter_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rows=[],
        replay=[],
    )

    def save():
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    save()
    with torch.no_grad():
        for point, slots, live, context in (
            ("tp2-32k", 168, 168, 32768),
            ("tp2-128k", 48, 44, 131072),
        ):
            fixture = make_fixture(slots, live, context)
            # Prefixes keep the same Q/physical mapping/cache bytes as the failing
            # served row. Restore mappings before publishing each longer length.
            for prefix in (64, 128, 256, 1024, 2048, 8192, 16384, context):
                publish_lengths(fixture, [prefix] * live)
                print(
                    json.dumps(dict(point=point, prefix=prefix, status="start")),
                    flush=True,
                )
                result["rows"].append(
                    dict(point=point, prefix=prefix, variants=collect(ua, fixture))
                )
                save()
            graphs, buffers, outputs = {}, {}, {}
            for variant in VARIANTS:
                name = variant["name"]
                outputs[name] = torch.empty_like(fixture["call"]["out"])
                with steer(ua, variant, {}):
                    graphs[name], buffers[name] = sweep.capture(
                        lambda v=variant, f=fixture, o=outputs[
                            name
                        ]: ua.unified_attention(**kwargs_for(f, v["register"], out=o)),
                        2,
                    )
            fixture["call"]["q"].view(torch.uint8).bitwise_xor_(0x80)
            prelaunch_guard(fixture)
            for graph in graphs.values():
                graph.replay()
            torch.cuda.synchronize()
            result["replay"].append(
                dict(
                    point=point,
                    variants={
                        name: metric(out, outputs["stock-st3"], output=True)
                        for name, out in outputs.items()
                    },
                )
            )
            save()
            del graphs, buffers, outputs, fixture
            torch.cuda.synchronize()
        result["completed"] = True
        save()
    print(
        json.dumps(
            dict(completed=True, diagnostic_only=True, nomination_allowed=False)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
