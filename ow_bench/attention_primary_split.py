"""BRIEF.md v1 + Amendment1: B4 opt-in split preflight through the public wrapper."""

import argparse
import importlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from ow_bench import attention_decode_sweep as sweep

_base_steer = sweep.steer


def expected_split(slots, enabled):
    if slots == 168:
        return 2 if enabled else 4
    if slots == 48:
        return 8
    raise AssertionError(f"Unexpected metadata slots: {slots}")


class LaunchAudit:
    """Check actual producer arguments; config observations alone do not prove dispatch."""

    def __init__(self, kernel, row, observed):
        self.kernel, self.row, self.observed = kernel, row, observed

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def audited(**kwargs):
            slots = kwargs["seq_lens_ptr"].numel()
            split = expected_split(slots, self.row.get("primary_split", False))
            assert tuple(grid) == (2, slots, split), (grid, slots, split)
            assert kwargs["NUM_SEGMENTS_PER_SEQ"] == split
            assert kwargs["num_query_heads"] == 32 and kwargs["IS_Q_FP8"]
            assert kwargs["segm_output_ptr"].shape[2:] == (split, 64)
            assert kwargs["segm_max_ptr"].shape[2] == split
            assert kwargs["segm_expsum_ptr"].shape[2] == split
            assert kwargs["num_warps"] == 1 and kwargs["num_stages"] == 3
            assert kwargs["waves_per_eu"] == 2
            self.observed["harness:producer_launch"] = dict(
                producer="kernel_unified_attention_decode_2h",
                grid=list(grid),
                segments=split,
                scratch_shape=list(kwargs["segm_output_ptr"].shape),
                primary_split=self.row.get("primary_split", False),
                num_stages=kwargs["num_stages"],
                num_warps=kwargs["num_warps"],
                seq_lens_dtype=str(kwargs["seq_lens_ptr"].dtype),
            )
            return launch(**kwargs)

        return audited


@contextmanager
def steer(ua, row, observed):
    reduce = ua._reduce_segments_gfx1250

    def audited_reduce(params, output, maximum, expsum, segments, tile, **kwargs):
        wanted = expected_split(params.num_seqs, row.get("primary_split", False))
        assert segments == wanted and tile == 64
        assert output.shape[2:] == (wanted, 64)
        assert maximum.shape[2] == expsum.shape[2] == wanted
        observed["harness:reduce_launch"] = dict(segments=segments, tile=tile)
        return reduce(params, output, maximum, expsum, segments, tile, **kwargs)

    with _base_steer(ua, row, observed), patch.object(
        ua,
        "kernel_unified_attention_decode_2h",
        LaunchAudit(ua.kernel_unified_attention_decode_2h, row, observed),
    ), patch.object(ua, "_reduce_segments_gfx1250", audited_reduce):
        yield


def assert_audit(observed, slots, enabled):
    wanted = expected_split(slots, enabled)
    assert observed["harness:producer_launch"]["segments"] == wanted, observed
    assert observed["harness:reduce_launch"]["segments"] == wanted, observed


def validate_real(
    ua, *, slots, live, context, use_sinks, ref, seq_lens_dtype=torch.int64
):
    kwargs, lengths = sweep.make_case(
        live,
        context,
        ua.e4m3_dtype,
        padded_slots=slots - live,
        use_sinks=use_sinks,
        seq_lens_dtype=seq_lens_dtype,
    )
    fp32 = sweep.reference(kwargs, lengths, ref)
    stock = torch.empty_like(kwargs["out"])
    records = []
    for enabled in (False, True):
        row = dict(
            name="split2" if enabled else "stock",
            producer="default",
            primary_split=enabled,
        )
        observed = {}
        with steer(ua, row, observed):
            ua.unified_attention(**kwargs)
            sweep.check(kwargs["out"], fp32)
            if not enabled:
                stock.copy_(kwargs["out"])
            parity = sweep.check(kwargs["out"], stock)
            graph, buffers = sweep.capture(lambda: ua.unified_attention(**kwargs), 3)
            kwargs["q"].view(torch.uint8).bitwise_xor_(0x80)
            graph_fp32 = sweep.reference(kwargs, lengths, ref)
            kwargs["out"].fill_(float("nan"))
            graph.replay()
            sweep.check(kwargs["out"], graph_fp32)
            del graph, buffers
        assert_audit(observed, slots, enabled)
        # End the candidate audit before a fresh stock launch uses its own split.
        graph_stock = torch.empty_like(stock)
        stock_observed = {}
        with steer(ua, dict(name="stock", producer="default"), stock_observed):
            ua.unified_attention(**dict(kwargs, out=graph_stock))
        assert_audit(stock_observed, slots, False)
        for audit in (observed, stock_observed):
            assert audit["harness:producer_launch"]["seq_lens_dtype"] == str(
                seq_lens_dtype
            )
        replay_parity = sweep.check(kwargs["out"], graph_stock)
        kwargs["q"].view(torch.uint8).bitwise_xor_(0x80)
        records.append(
            dict(
                status="pass",
                slots=slots,
                live=live,
                context=context,
                sinks=use_sinks,
                primary_split=enabled,
                seq_lens_dtype=str(seq_lens_dtype),
                eager_parity=parity,
                replay_parity=replay_parity,
                launch_configs=observed,
                replay_stock_launch_configs=stock_observed,
            )
        )
    return records


def validate_edges(ua, *, enabled, use_sinks, ref, seq_lens_dtype=torch.int64):
    row = dict(
        name="split2" if enabled else "stock", producer="default", primary_split=enabled
    )
    with patch.object(sweep, "steer", steer):
        result = sweep.graph_correctness(
            ua,
            row,
            ua.e4m3_dtype,
            ref,
            use_sinks=use_sinks,
            padded_slots=160,
            seq_lens_dtype=seq_lens_dtype,
        )
    assert result["status"] == "pass", result
    assert result["padded_slots"] == 160
    for phase in result["phases"]:
        assert_audit(phase["stock_launch_configs"], 168, False)
        assert_audit(phase["candidate_launch_configs"], 168, enabled)
        for name in ("stock_launch_configs", "candidate_launch_configs"):
            assert phase[name]["harness:producer_launch"]["seq_lens_dtype"] == str(
                seq_lens_dtype
            )
    return dict(primary_split=enabled, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Requires a controller-scheduled GPU")
    torch.cuda.set_device(0)
    ua = importlib.import_module("aiter.ops.triton.attention.unified_attention")
    assert ua.DEVICE_ARCH == "gfx1250"
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = sweep.load_attention_reference().ref_paged_attn
    result = dict(brief="v1", amendment=1, completed=False, rows=[], edge_rows=[])

    def save():
        args.json.write_text(json.dumps(result, indent=2) + "\n")

    save()
    with torch.no_grad():
        for seq_lens_dtype in (torch.int64, torch.int32):
            for slots, live, context in ((168, 168, 32768), (48, 44, 131072)):
                for use_sinks in (True, False):
                    result["rows"].extend(
                        validate_real(
                            ua,
                            slots=slots,
                            live=live,
                            context=context,
                            use_sinks=use_sinks,
                            ref=ref,
                            seq_lens_dtype=seq_lens_dtype,
                        )
                    )
                    save()
            for enabled in (False, True):
                for use_sinks in (True, False):
                    result["edge_rows"].append(
                        validate_edges(
                            ua,
                            enabled=enabled,
                            use_sinks=use_sinks,
                            ref=ref,
                            seq_lens_dtype=seq_lens_dtype,
                        )
                    )
                    save()
    result["completed"] = True
    save()
    print(
        json.dumps(
            dict(brief="v1", amendment=1, status="pass", real_rows=16, edge_rows=8)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
