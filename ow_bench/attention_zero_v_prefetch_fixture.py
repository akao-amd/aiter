"""BRIEF.md v1 + Amendment1: frozen REQ22 fixture math for the independent page-layout screen."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from ow_bench import attention_decode_sweep as sweep

BASELINE = "f409f7cca7247b5ae5abc1f396dae883acaafbb3"
BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn
RMS_LIMIT = 0.002
CALLS, BANKS = 8, 4


@dataclass(frozen=True)
class Spec:
    name: str
    slots: int
    live: int
    context: int
    maximum: int
    pool_pages: int
    token_stride: int = 256
    strided_q: bool = False
    edges: bool = False
    sink: str = "bf16"
    length_type: str = "int64"
    qk_amplitude: float = 1.0
    cancel: bool = False
    nonunit: bool = False

    @property
    def split(self):
        return 2 if self.slots == 168 else 8


PRIMARY = Spec("tp2-32k", 168, 168, 32768, 131136, 196608)
SECONDARY = Spec("tp2-128k", 48, 44, 131072, 132160, 196608)


def edge_specs():
    return (
        Spec(
            "edge-strided",
            168,
            14,
            2049,
            2049,
            8192,
            512,
            True,
            True,
            "fp32",
            "int32",
            nonunit=True,
        ),
        Spec("edge-empty", 48, 14, 2049, 2049, 2048, edges=True, sink="none"),
        Spec(
            "edge-small-cancel",
            48,
            14,
            2049,
            2049,
            2048,
            edges=True,
            qk_amplitude=0.0625,
            cancel=True,
        ),
    )


def mapping(spec):
    assert spec.slots in (48, 168) and 0 < spec.live <= spec.slots
    assert 0 < spec.context <= spec.maximum <= 132160
    assert spec.pool_pages < 2**25 and spec.pool_pages > spec.live * (
        (spec.context + 63) // 64
    )
    assert spec.token_stride >= 256 and spec.token_stride % 16 == 0
    columns, pages = (spec.maximum + 63) // 64, (spec.context + 63) // 64
    count = spec.live * pages
    ids = np.arange(count, dtype=np.int64).reshape(spec.live, pages)
    middle = count // 2
    ids = np.where(ids >= middle, ids + spec.pool_pages - count, ids)
    table = np.zeros((192, columns), dtype=np.int32)
    table[: spec.live, :pages] = ids[:, ::-1]
    lengths = [spec.context] * spec.live + [0] * (spec.slots - spec.live)
    if spec.edges:
        pattern = (0, 1, 7, 63, 64, 65, 127, 128, 129, 257, 1023, 1024, 2048, 2049)
        lengths[: spec.live] = [pattern[i % len(pattern)] for i in range(spec.live)]
    assert 0 <= int(table.min()) <= int(table.max()) < spec.pool_pages
    assert len(np.unique(table[: spec.live, :pages])) == count
    return table, lengths


def validate_cpu():
    witnesses = 0
    for spec in (PRIMARY, SECONDARY, *edge_specs()):
        table, lengths = mapping(spec)
        for row in (0, spec.live - 1, spec.slots - 1, 191):
            for column in (0, (spec.context - 1) // 64, table.shape[1] - 1):
                for token, head, channel in ((0, 0, 0), (63, 3, 63)):
                    offset = (
                        (int(table[row, column]) * 64 + token) * spec.token_stride
                        + head * 64
                        + channel
                    )
                    assert 0 <= offset < spec.pool_pages * 64 * spec.token_stride
                    witnesses += 1
        assert len(lengths) == spec.slots and all(
            0 <= x <= spec.maximum for x in lengths
        )
        if spec.pool_pages == 196608:
            assert int(table.max()) * 64 * spec.token_stride > 2**31
    return dict(status="pass", specs=5, address_witnesses=witnesses, gpu_executed=False)


def guarded(shape, dtype, strided=False):
    factor = 2 if strided else 1
    size = math.prod(shape) * factor * {BF16: 2, FP8: 1}[dtype]
    pool = torch.full((size + 512,), 0xA5, dtype=torch.uint8, device="cuda")
    logical = pool[256:-256].view(dtype)
    if strided:
        logical = logical.reshape(shape[0], 2, *shape[1:])[:, 0]
    else:
        logical = logical.reshape(shape)
    return pool, logical


def make_fixture(spec, bank=0, fmt="bf16"):
    torch.manual_seed(120521 + bank)
    table_cpu, lengths = mapping(spec)
    table = torch.tensor(table_cpu, dtype=torch.int32, device="cuda")
    ids = torch.tensor(np.unique(table_cpu), dtype=torch.int64, device="cuda")
    pools, cache = {}, {}
    for field in ("k", "v"):
        pool = torch.full(
            (spec.pool_pages + 2, 64, spec.token_stride),
            0xA5,
            dtype=torch.uint8,
            device="cuda",
        )
        inner = pool[1:-1]
        values = inner[:, :, :256].view(FP8).reshape(spec.pool_pages, 64, 4, 64)
        # Finite poison is safe for masked PV: zero times NaN is still NaN.
        inner[:, :, :256].fill_(0)
        for begin in range(0, ids.numel(), 512):
            chosen = ids[begin : begin + 512]
            sample = torch.randn(
                (chosen.numel(), 64, 4, 64), dtype=torch.float32, device="cuda"
            )
            if field == "k":
                sample.mul_(spec.qk_amplitude)
            if field == "v" and spec.cancel:
                sample[:, 1::2] = -sample[:, ::2]
            values.view(torch.uint8)[chosen] = sample.to(FP8).view(torch.uint8)
        pools[field], cache[field] = pool, values
    q_pool, q = guarded((spec.slots, 32, 64), FP8, spec.strided_q)
    q.copy_(
        (
            torch.randn(q.shape, dtype=torch.float32, device="cuda") * spec.qk_amplitude
        ).to(FP8)
    )
    fp8out = fmt != "bf16"
    out_pool, out = guarded(q.shape, FP8 if fp8out else BF16, spec.strided_q)
    sink_dtype = dict(bf16=BF16, fp32=torch.float32).get(spec.sink)
    sinks = (
        None
        if sink_dtype is None
        else torch.randn((32,), dtype=sink_dtype, device="cuda")
    )
    descales = (0.5, 0.25, 2.0) if spec.nonunit else (1.0, 1.0, 1.0)
    call = dict(
        q=q,
        **cache,
        out=out,
        block_table=table,
        cu_seqlens_q=torch.arange(spec.slots + 1, dtype=torch.int32, device="cuda"),
        seqused_k=torch.tensor(
            lengths, dtype=getattr(torch, spec.length_type), device="cuda"
        ),
        max_seqlen_q=1,
        max_seqlen_k=spec.maximum,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        softcap=0,
        backend="gluon",
        equal_seqlen_q=True,
        sinks=sinks,
        **{
            f"{name}_descale": torch.full(
                (1,), scale, dtype=torch.float32, device="cuda"
            )
            for name, scale in zip(("q", "k", "v"), descales)
        },
    )
    if fp8out:
        shift = int(fmt.rsplit("shift", 1)[1])
        call["output_scale"] = torch.full(
            (1,), 2**-shift, dtype=torch.float32, device="cuda"
        )
    fixture = dict(
        spec=spec,
        bank=bank,
        format=fmt,
        call=call,
        lengths=lengths,
        table_cpu=table_cpu,
        ids=ids,
        pools=pools,
        q_pool=q_pool,
        out_pool=out_pool,
    )
    fixture["q_storage_before"] = q_pool.clone()
    poison_tail(fixture, lengths)
    prelaunch(fixture)
    return fixture


def poison_tail(fixture, lengths):
    table, call = fixture["table_cpu"], fixture["call"]
    for row, length in enumerate(lengths):
        if length and length % 64:
            page = int(table[row, length // 64])
            for field, value in (("k", 32.0), ("v", -64.0)):
                call[field][page, length % 64 :].fill_(value)


def guards(fixture, q_changed=False):
    for field in ("q_pool", "out_pool"):
        pool = fixture[field]
        assert bool((pool[:256] == 0xA5).all()) and bool((pool[-256:] == 0xA5).all())
    spec = fixture["spec"]
    if spec.strided_q:
        for field in ("q_pool", "out_pool"):
            inner = fixture[field][256:-256]
            assert bool((inner.reshape(spec.slots, 2, -1)[:, 1] == 0xA5).all())
    if not q_changed:
        assert torch.equal(fixture["q_pool"], fixture["q_storage_before"])
    for pool in fixture["pools"].values():
        assert bool((pool[[0, -1]] == 0xA5).all())
        if spec.token_stride > 256:
            assert bool((pool[:, :, 256:] == 0xA5).all())


def prelaunch(fixture, q_changed=False):
    spec, call = fixture["spec"], fixture["call"]
    assert call["q"].shape == call["out"].shape == (spec.slots, 32, 64)
    assert call["block_table"].shape == fixture["table_cpu"].shape
    assert (
        call["block_table"].dtype == torch.int32 and call["block_table"].stride(1) == 1
    )
    assert bool(
        ((call["block_table"] >= 0) & (call["block_table"] < spec.pool_pages)).all()
    )
    lengths = call["seqused_k"]
    assert bool(((lengths >= 0) & (lengths <= spec.maximum)).all())
    assert lengths.shape == (spec.slots,) and lengths.stride(0) == 1
    assert lengths.dtype == getattr(torch, spec.length_type)
    for field in ("k", "v"):
        assert call[field].shape == (spec.pool_pages, 64, 4, 64)
        assert call[field].stride() == (
            64 * spec.token_stride,
            spec.token_stride,
            64,
            1,
        )
        assert call[field].storage_offset() == 64 * spec.token_stride
    guards(fixture, q_changed)


def active_mask(fixture):
    return fixture["call"]["seqused_k"] > 0


def relative(actual, expected, active=None):
    a, b = actual.float(), expected.float()
    if active is not None:
        assert active.dtype == torch.bool and active.shape == (actual.shape[0],)
        a, b = a[active], b[active]
    assert a.shape == b.shape and a.numel() > 0
    assert bool(torch.isfinite(a).all() & torch.isfinite(b).all())
    difference = a - b
    rms = difference.square().mean().sqrt().item()
    denom = b.square().mean().sqrt().item()
    value = rms / max(denom, 1e-12)
    assert math.isfinite(value)
    return dict(
        rms=rms,
        denominator=denom,
        relative_rms=value,
        max_abs=difference.abs().max().item(),
    )


def parity(actual, stock, active):
    assert actual.shape == stock.shape
    assert active.dtype == torch.bool and active.shape == (actual.shape[0],)
    assert bool(active.any())
    # REQ18r1 established stock NaNs in zero-length rows. Their bytes must agree;
    # every positive-length row still passes the original finite numerical gates.
    assert torch.equal(
        actual.view(torch.uint8)[~active], stock.view(torch.uint8)[~active]
    )
    record = relative(actual, stock, active)
    assert record["relative_rms"] <= RMS_LIMIT, record
    torch.testing.assert_close(
        actual.float()[active], stock.float()[active], atol=0.015, rtol=0.01
    )
    return dict(
        status="pass",
        **record,
        fixed_rms_limit=RMS_LIMIT,
        element_atol=0.015,
        element_rtol=0.01,
        active_rows=int(active.sum().item()),
        empty_rows=int((~active).sum().item()),
        empty_bytes_exact=True,
    )


def exact(actual, expected, active=None):
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    values = actual.float() if active is None else actual.float()[active]
    assert values.numel() > 0 and bool(torch.isfinite(values).all())
    return dict(status="pass", exact=True, finite=True)


def repo_reference(fixture):
    call = fixture["call"]
    reference = sweep.load_attention_reference().ref_paged_attn
    rows = []
    for row, length in enumerate(fixture["lengths"]):
        if length:
            local = dict(
                call,
                q=call["q"][row : row + 1],
                block_table=call["block_table"][row : row + 1],
            )
            rows.append(sweep.reference(local, [length], reference))
    assert rows
    return torch.cat(rows)
