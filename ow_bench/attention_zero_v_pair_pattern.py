"""BRIEF v1 + Amendment1: deterministic synthetic QK adjacency preparation.

Patterns approximate the REQ38 benchmark random-ID KV transition mix;
they are synthetic Q/K inputs, not a replay of the measured KV bytes.
Nothing executes a GPU kernel or relaxes certificate/ownership gates.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def counters(zero, segment):
    assert zero.dtype == np.bool_ and zero.ndim == 2 and zero.shape[1] == 256
    before, after = zero[:, :-1], zero[:, 1:]
    counts = dict(
        full_pages=int(zero.size),
        zero_pair_pages=int(zero.sum()),
        zero_to_zero=int((before & after).sum()),
        zero_to_nonzero=int((before & ~after).sum()),
        nonzero_to_zero=int((~before & after).sum()),
        nonzero_to_nonzero=int((~before & ~after).sum()),
        first_zero=int(zero[:, 0].sum()),
        last_zero=int(zero[:, -1].sum()),
    )
    counts["zero_runs"] = counts["first_zero"] + counts["nonzero_to_zero"]
    counts["predictor_skipped_v_pages"] = counts["zero_to_zero"] + (
        counts["first_zero"] if segment == 0 else 0
    )
    assert (
        counts["zero_pair_pages"]
        == counts["zero_to_zero"] + counts["nonzero_to_zero"] + counts["first_zero"]
    )
    assert (
        counts["zero_pair_pages"]
        == counts["zero_to_zero"] + counts["zero_to_nonzero"] + counts["last_zero"]
    )
    assert (
        counts["full_pages"]
        - sum(
            counts[k]
            for k in (
                "zero_to_zero",
                "zero_to_nonzero",
                "nonzero_to_zero",
                "nonzero_to_nonzero",
            )
        )
        == zero.shape[0]
    )
    return counts


def make_pattern(totals, segment, bank):
    # Fixed seeds are declared before any native timing; no seed selection.
    rng = np.random.default_rng(120648 + 257 * bank + 17 * segment)
    rows, pages = 168 * 2, 256
    transitions = sum(
        totals[k]
        for k in (
            "zero_to_zero",
            "zero_to_nonzero",
            "nonzero_to_zero",
            "nonzero_to_nonzero",
        )
    )
    first = totals["full_pages"] - transitions
    p_first = totals["first_zero"] / first
    p_zero_after_zero = totals["zero_to_zero"] / (
        totals["zero_to_zero"] + totals["zero_to_nonzero"]
    )
    p_zero_after_nonzero = totals["nonzero_to_zero"] / (
        totals["nonzero_to_zero"] + totals["nonzero_to_nonzero"]
    )
    zero = np.zeros((rows, pages), dtype=np.bool_)
    zero[:, 0] = rng.random(rows) < p_first
    assert segment == 0 or not zero[:, 0].any()
    for j in range(1, pages):
        probability = np.where(zero[:, j - 1], p_zero_after_zero, p_zero_after_nonzero)
        zero[:, j] = rng.random(rows) < probability
    if segment == 1:
        # Physical page0 contains the uncertifiable sink slot. The two
        # pairs of logical seq0 end there; they stay nonzero and load V.
        zero[:2, -1] = False
    return zero


def rounded_probability_oracle(zero, segment):
    # Q=1, K=0 or -2 in all64 own-head channels, unit descales,
    # scale1/8; the block-diagonal opposite-head half contributes zero.
    score = torch.from_numpy(np.where(zero, -16.0, 0.0).astype(np.float32))
    maximum = torch.full((zero.shape[0],), 0.0 if segment == 0 else -float("inf"))
    observed = np.zeros_like(zero)
    for j in range(zero.shape[1]):
        maximum = torch.maximum(maximum, score[:, j])
        p = torch.exp2((score[:, j] - maximum) * 1.4426950408889634)
        codes = p.to(torch.float8_e4m3fn).view(torch.uint8)
        assert bool(((codes == 0) | (codes == 56)).all())
        observed[:, j] = (codes == 0).numpy()
    assert np.array_equal(observed, zero)
    return dict(
        p8_codes=[0, 56],
        exact_synthetic_zero_pattern=True,
        initial_maximum=0 if segment == 0 else "-inf",
        CPU_only=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = HERE / "data/attention_zero_v_pair_reference.json"
    reference = json.loads(path.read_text())
    assert reference["origin"] == "benchmark_random_id_kv"
    segments = []
    for row in reference["segments"]:
        segment, totals = row["segment"], row["totals"]
        patterns = [make_pattern(totals, segment, bank) for bank in range(4)]
        oracles = [rounded_probability_oracle(zero, segment) for zero in patterns]
        cs = [counters(zero, segment) for zero in patterns]
        aggregate = {k: sum(c[k] for c in cs) for k in cs[0]}
        zero_fraction = aggregate["zero_pair_pages"] / aggregate["full_pages"]
        mean_run = aggregate["zero_pair_pages"] / aggregate["zero_runs"]
        measured_zero_fraction = totals["zero_pair_pages"] / totals["full_pages"]
        measured_mean_run = totals["zero_pair_pages"] / totals["zero_runs"]
        assert abs(zero_fraction - measured_zero_fraction) <= (
            0.01 if segment == 0 else 0.0005
        )
        assert abs(mean_run / measured_mean_run - 1) <= (0.1 if segment == 0 else 0.5)
        segments.append(
            dict(
                segment=segment,
                fixed_seed_formula="120648 + 257*bank + 17*segment",
                banks=[
                    dict(
                        bank=i,
                        shape=list(z.shape),
                        pattern_sha256=hashlib.sha256(z.tobytes()).hexdigest(),
                        counters=cs[i],
                        rounded_P8_oracle=oracles[i],
                    )
                    for i, z in enumerate(patterns)
                ],
                synthetic_totals=aggregate,
                zero_fraction=zero_fraction,
                mean_zero_run_pages=mean_run,
                measured_zero_fraction=measured_zero_fraction,
                measured_mean_zero_run_pages=measured_mean_run,
            )
        )
    pages = sum(r["synthetic_totals"]["full_pages"] for r in segments)
    omitted = sum(r["synthetic_totals"]["predictor_skipped_v_pages"] for r in segments)
    predictor_pct = 50 * omitted / pages
    reference_pct = reference["combined"]["conditional_predictor_V_requested_pct"]
    assert abs(predictor_pct - reference_pct) <= 0.5
    result = dict(
        brief="v1 + Amendment1",
        completed=True,
        diagnostic_only=True,
        origin="synthetic_QK_patterns_approximating_benchmark_random_id_KV_adjacency",
        segments=segments,
        synthetic_conditional_predictor_KV_saving_pct=predictor_pct,
        measured_conditional_predictor_KV_saving_pct=reference_pct,
        all_finite_V_certificates_assumed=True,
        native_counter_gate_required=True,
        candidate_numerical_gate_required=True,
        live_owner_flag_required=True,
        writer_cost_debit_required=True,
        production_alias_migration=False,
        GPU_executed=False,
        measured_energy=False,
        nomination_allowed=False,
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        processor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limits=__doc__,
    )
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            dict(
                completed=True,
                synthetic_predictor_pct=predictor_pct,
                segment_mean_runs=[r["mean_zero_run_pages"] for r in segments],
                GPU_executed=False,
            )
        )
    )


if __name__ == "__main__":
    main()
