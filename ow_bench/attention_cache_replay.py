"""BRIEF.md v1 + Amendment1: observable KV mutation and exact restoration gates."""

import math

import torch


def mutation_change(actual, before):
    a, b = actual.float(), before.float()
    assert bool(torch.isfinite(a).all() & torch.isfinite(b).all())
    denominator = b.square().mean().sqrt().item()
    rms = (a - b).square().mean().sqrt().item()
    relative = rms / max(denominator, 1e-30)
    assert math.isfinite(relative) and denominator > 1e-8
    assert relative >= 0.02, ("Mutation is too weak to expose a stale read", relative)
    return dict(rms=rms, reference_rms=denominator, relative_rms=relative)


def content_replay(ua, fixture, variant, *, backend, steer, flip_pool_sign):
    backend.prelaunch_guard(fixture)
    fp8 = fixture["call"]["out"].dtype == ua.e4m3_dtype
    graphs, buffers, outputs, captures = {}, {}, {}, {}
    for selected in ("stock", variant):
        out = torch.empty_like(fixture["call"]["out"])
        observed = {}
        with steer(ua, selected, observed):
            graph, storage = backend.sweep.capture(
                lambda s=selected, o=out: ua.unified_attention(
                    **backend.kwargs_for(fixture, s != "stock", out=o)
                ),
                3,
            )
        assert observed.get("producer") and observed.get("reduce")
        graphs[selected], buffers[selected] = graph, storage
        outputs[selected], captures[selected] = out, observed
    torch.cuda.synchronize()
    original = {name: out.clone() for name, out in outputs.items()}
    phases = []
    for name in ("k", "v"):
        flipped = False
        try:
            flip_pool_sign(fixture, name)
            flipped = True
            torch.cuda.synchronize()
            backend.prelaunch_guard(fixture)
            for out in outputs.values():
                out.view(torch.uint8).fill_(0x7F if fp8 else 0xFF)
            for graph in graphs.values():
                graph.replay()
            torch.cuda.synchronize()
            fresh, eager_audits = {}, {}
            for selected in ("stock", variant):
                eager = torch.empty_like(outputs[selected])
                observed = {}
                with steer(ua, selected, observed):
                    ua.unified_attention(
                        **backend.kwargs_for(fixture, selected != "stock", out=eager)
                    )
                torch.testing.assert_close(
                    outputs[selected].float(), eager.float(), atol=0, rtol=0
                )
                fresh[selected], eager_audits[selected] = eager, observed
            if name == "v":
                torch.testing.assert_close(
                    fresh["stock"].float(), -original["stock"].float(), atol=0, rtol=0
                )
            phase = dict(
                pool=name,
                status="pass",
                observable_change=mutation_change(fresh["stock"], original["stock"]),
                candidate_vs_stock=backend.parity(
                    fresh[variant], fresh["stock"], fp8=fp8
                ),
                replay_vs_fresh_exact=True,
                v_stock_negation_exact=name == "v",
                eager_audits=eager_audits,
            )
        finally:
            if flipped:
                flip_pool_sign(fixture, name)
                torch.cuda.synchronize()
        backend.prelaunch_guard(fixture)
        for graph in graphs.values():
            graph.replay()
        torch.cuda.synchronize()
        for selected in ("stock", variant):
            torch.testing.assert_close(
                outputs[selected].float(), original[selected].float(), atol=0, rtol=0
            )
        phase["restored_replay_exact"] = True
        phases.append(phase)
    return dict(status="pass", phases=phases, capture_audits=captures)
