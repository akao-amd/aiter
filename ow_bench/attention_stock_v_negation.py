"""BRIEF.md v1 + Amendment1: isolate the stock V-negation oracle, no timing.

This diagnostic retains the original benchmark gates. It records the failed
metamorphic assertion separately from candidate/stock and replay/fresh parity.
It cannot nominate a policy or authorize a serving run.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess

import torch

from ow_bench import attention_stock_cache_policy as bench
from ow_bench.attention_cache_replay import mutation_change


def metrics(actual, expected):
    a, b = actual.float(), expected.float()
    assert a.shape == b.shape and a.numel() > 0
    assert bool(torch.isfinite(a).all() & torch.isfinite(b).all())
    diff = a - b
    rms = diff.square().mean().sqrt().item()
    denominator = b.square().mean().sqrt().item()
    relative = rms / max(denominator, 1e-30)
    assert all(math.isfinite(value) for value in (rms, denominator, relative))
    indices = diff.abs().flatten().topk(min(8, diff.numel())).indices
    return dict(
        rms=rms,
        reference_rms=denominator,
        relative_rms=relative,
        max_abs=diff.abs().max().item(),
        exact_fraction=(a == b).float().mean().item(),
        elements=a.numel(),
        largest=[
            dict(
                index=int(i),
                actual=a.flatten()[i].item(),
                expected=b.flatten()[i].item(),
            )
            for i in indices
        ],
    )


def exact(actual, expected):
    torch.testing.assert_close(actual.float(), expected.float(), atol=0, rtol=0)
    return True


def partials(ua, fixture, variant):
    bench.prelaunch_guard(fixture)
    observed = {}
    with bench.steer(ua, variant, observed):
        acc, maximum, denominator = ua.unified_attention(
            **bench.kwargs_for(fixture, out=fixture["call"]["out"], partial=True)
        )
    assert observed.get("producer") and not observed.get("reduce")
    live = fixture["live"]
    split = 2
    assert acc.shape == (live, 32, split, 64)
    assert maximum.shape == denominator.shape == (live, 32, split)
    assert acc.dtype == maximum.dtype == denominator.dtype == torch.float32
    lengths = torch.tensor(fixture["lengths"], dtype=torch.int64, device=acc.device)
    tiles = (lengths + 63) // 64
    per_split = (tiles + split - 1) // split
    starts = per_split[:, None] * torch.arange(
        split, dtype=torch.int64, device=acc.device
    )
    active = starts < tiles[:, None]
    active = active[:, None, :].expand(live, 32, split)
    return dict(
        acc=acc[active].clone(),
        maximum=maximum[active].clone(),
        denominator=denominator[active].clone(),
        active_segments=int(active.sum().item()),
        audit=observed,
    )


def inspect_case(ua, fixture, variant):
    bench.prelaunch_guard(fixture)
    fp8 = fixture["call"]["out"].dtype == ua.e4m3_dtype
    graph_outputs, graphs, storage, captured = {}, {}, {}, {}
    baseline, warmup_checks, baseline_audits = {}, {}, {}
    original_bytes = {
        name: fixture["call"][name].view(torch.uint8).clone()
        for name in ("q", "seqused_k")
    }
    for selected in ("stock", variant):
        out = torch.empty_like(fixture["call"]["out"])
        observed = {}
        with bench.steer(ua, selected, observed):
            graph, buffers = bench.sweep.capture(
                lambda s=selected, o=out: ua.unified_attention(
                    **bench.kwargs_for(fixture, out=o)
                ),
                3,
            )
        assert observed.get("producer") and observed.get("reduce")
        torch.cuda.synchronize()
        warm = out.clone()
        graph.replay()
        torch.cuda.synchronize()
        warmup_checks[selected] = exact(out, warm)
        fresh = torch.empty_like(out)
        eager = {}
        with bench.steer(ua, selected, eager):
            ua.unified_attention(**bench.kwargs_for(fixture, out=fresh))
        baseline_audits[selected] = eager
        exact(out, fresh)
        graph_outputs[selected], graphs[selected], storage[selected] = (
            out,
            graph,
            buffers,
        )
        captured[selected], baseline[selected] = observed, out.clone()
    baseline_gate = bench.parity(baseline[variant], baseline["stock"], fp8=fp8)
    baseline_exact = exact(baseline[variant], baseline["stock"])
    baseline_partials = {
        selected: partials(ua, fixture, selected) for selected in ("stock", variant)
    }
    phases = []
    for name in ("k", "v"):
        flipped = False
        try:
            bench.flip_pool_sign(fixture, name)
            flipped = True
            torch.cuda.synchronize()
            bench.prelaunch_guard(fixture)
            for out in graph_outputs.values():
                out.view(torch.uint8).fill_(
                    0x7F if out.dtype == ua.e4m3_dtype else 0xFF
                )
            for graph in graphs.values():
                graph.replay()
            torch.cuda.synchronize()
            fresh, audits = {}, {}
            for selected in ("stock", variant):
                out = torch.empty_like(graph_outputs[selected])
                observed = {}
                with bench.steer(ua, selected, observed):
                    ua.unified_attention(**bench.kwargs_for(fixture, out=out))
                exact(graph_outputs[selected], out)
                fresh[selected], audits[selected] = out, observed
            output_gate = bench.parity(fresh[variant], fresh["stock"], fp8=fp8)
            candidate_exact = exact(fresh[variant], fresh["stock"])
            changed = mutation_change(fresh["stock"], baseline["stock"])
            mutated = {
                selected: partials(ua, fixture, selected)
                for selected in ("stock", variant)
            }
            partial_exact = {
                key: exact(mutated[variant][key], mutated["stock"][key])
                for key in ("acc", "maximum", "denominator")
            }
            oracle = None
            if name == "v":
                qk_exact = {
                    key: exact(mutated["stock"][key], baseline_partials["stock"][key])
                    for key in ("maximum", "denominator")
                }
                oracle = dict(
                    stock_output_negation=metrics(
                        fresh["stock"], -baseline["stock"].float()
                    ),
                    stock_acc_negation=metrics(
                        mutated["stock"]["acc"], -baseline_partials["stock"]["acc"]
                    ),
                    qk_partials_unchanged_exact=qk_exact,
                    original_assertion_exact=bool(
                        torch.equal(fresh["stock"].float(), -baseline["stock"].float())
                    ),
                )
            phase = dict(
                pool=name,
                replay_fresh_exact=True,
                candidate_stock_exact=candidate_exact,
                output_gate=output_gate,
                observable_change=changed,
                candidate_stock_partials_exact=partial_exact,
                partial_audits={name: row["audit"] for name, row in mutated.items()},
                original_negation_oracle=oracle,
                eager_audits=audits,
                active_segments=mutated["stock"]["active_segments"],
            )
        finally:
            if flipped:
                bench.flip_pool_sign(fixture, name)
                torch.cuda.synchronize()
        bench.prelaunch_guard(fixture)
        for graph in graphs.values():
            graph.replay()
        torch.cuda.synchronize()
        for selected in ("stock", variant):
            exact(graph_outputs[selected], baseline[selected])
        for key, original in original_bytes.items():
            assert torch.equal(fixture["call"][key].view(torch.uint8), original)
        phase["restored_replay_exact"] = True
        phase["query_and_length_bytes_unchanged"] = True
        phases.append(phase)
    return dict(
        status="pass",
        baseline_gate=baseline_gate,
        baseline_candidate_stock_exact=baseline_exact,
        capture_warmup_equals_first_replay_exact=warmup_checks,
        initial_eager_audits=baseline_audits,
        initial_partial_audits={
            name: row["audit"] for name, row in baseline_partials.items()
        },
        capture_audits=captured,
        phases=phases,
        numerical_gate_unchanged=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available() and os.environ.get("TWIN_BUSY") == "0"
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250"
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(
        brief="v1",
        amendment=1,
        completed=False,
        diagnostic_only=True,
        nomination_allowed=False,
        timing_performed=False,
        numerical_gate_changed=False,
        original_benchmark_gate_changed=False,
        twin_busy=0,
        aiter_pin=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_benchmark_sha256=hashlib.sha256(
            Path(bench.__file__).read_bytes()
        ).hexdigest(),
        cases=[],
    )

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    with torch.no_grad():
        for fp8 in (False, True):
            fixture = bench.make_fixture(
                168, 8, 2049, edges=True, dtype=torch.int64, output_fp8=fp8
            )
            for variant in bench.VARIANTS:
                result["active_case"] = dict(fp8=fp8, variant=variant)
                save()
                print(
                    json.dumps(dict(status="inspecting", **result["active_case"])),
                    flush=True,
                )
                try:
                    record = inspect_case(ua, fixture, variant)
                except Exception as error:
                    result["failed_case"] = dict(
                        **result["active_case"],
                        error_type=type(error).__name__,
                        error=str(error)
                    )
                    save()
                    raise
                record.update(result["active_case"])
                record["fixture_lengths"] = list(fixture["lengths"])
                result["cases"].append(record)
                result.pop("active_case")
                save()
            del fixture
    assert len(result["cases"]) == 8
    result["completed"] = True
    result["stock_negation_failures"] = sum(
        not row["phases"][1]["original_negation_oracle"]["original_assertion_exact"]
        for row in result["cases"]
    )
    save()
    print(
        json.dumps(
            dict(
                completed=True,
                diagnostic_only=True,
                nomination_allowed=False,
                cases=8,
                stock_negation_failures=result["stock_negation_failures"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
