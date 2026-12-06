# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Private GPU fixtures for certificate primitives, with byte guards and readback."""

import hashlib
import json
import os
from pathlib import Path
import re

import torch

from ow_bench import attention_v_certificate_kernels as kernels
from ow_bench.attention_v_certificate_spec import (
    WORD_MASK,
    finite_codes,
    invalidate_word,
    page_word,
    publish_word,
    signed_word,
    touched_bytes,
)

GUARD = 8
GUARD_WORD = 0x123456789ABCDEF


def digest(tensor):
    return hashlib.sha256(
        tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def byte_record(tensor):
    raw = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    sha = hashlib.sha256(raw).hexdigest()
    path = Path(os.environ["CODEXA_REQ39_OUT"]) / "bytes" / (sha + ".bin")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    return dict(sha256=sha, size=len(raw))


def native_record(launch, root):
    compiled, context = launch
    payloads = {
        key: value.encode() if isinstance(value, str) else value
        for key, value in compiled.asm.items()
        if key in ("ttir", "ttgir", "llir", "amdgcn", "hsaco")
    }
    metadata = {
        key: getattr(compiled.metadata, key)
        for key in (
            "name",
            "arch",
            "backend_name",
            "triton_version",
            "warp_size",
            "num_warps",
            "num_ctas",
            "num_stages",
            "shared",
            "global_scratch_size",
        )
    }
    payloads["metadata.json"] = json.dumps(metadata, sort_keys=True).encode()
    assert {"ttir", "ttgir", "llir", "amdgcn"} <= payloads.keys()
    hashes = {key: hashlib.sha256(raw).hexdigest() for key, raw in payloads.items()}
    bundle = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    directory = root / "native" / bundle
    directory.mkdir(parents=True, exist_ok=True)
    for key, raw in payloads.items():
        path = directory / (compiled.metadata.name + "." + key)
        if path.exists():
            assert path.read_bytes() == raw
        else:
            path.write_bytes(raw)
    assembly = payloads["amdgcn"].decode()
    atomic_ops = re.findall(r"^\s+(\w*atomic\w*)\b", assembly, re.M)
    if context["kind"] == "writer":
        assert bool(atomic_ops) is context["publish"]
    if atomic_ops:
        assert all("b64" in op for op in atomic_ops)
    resources = {
        key: int(re.search(r"\." + key + r":\s*(\d+)", assembly)[1])
        for key in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count")
    }
    resources.update(
        shared=compiled.metadata.shared,
        scratch=compiled.metadata.global_scratch_size,
        private=int(
            re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", assembly)[1]
        ),
        static_shared=int(
            re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", assembly)[1]
        ),
    )
    assert all(
        resources[key] == 0
        for key in ("scratch", "private", "vgpr_spill_count", "sgpr_spill_count")
    )
    return dict(
        bundle=bundle,
        name=compiled.metadata.name,
        payload_sha256=hashes,
        resources=resources,
        context=context,
        atomic_ops=atomic_ops,
    )


class Fixture:
    """Own a page64/head64 byte arena, words, source rows and live device flag."""

    def __init__(self, slots, heads, dtype, strided, capacity=256):
        assert 0 < slots <= capacity and capacity % 64 == 0
        assert heads in (1, 4, 8) and dtype in (torch.bfloat16, torch.float32)
        self.slots, self.heads, self.capacity = slots, heads, capacity
        self.strided, self.dtype = strided, dtype
        channel = 2 if strided else 1
        head = 64 * channel + (11 if strided else 0)
        token = heads * head + (17 if strided else 0)
        self.value_base = torch.full(
            (32 + capacity * token + 32,), 23, dtype=torch.uint8, device="cuda"
        )
        self.values = torch.as_strided(
            self.value_base, (capacity, heads, 64), (token, head, channel), 32
        )
        count = capacity // 64 * heads
        self.word_base = torch.full(
            (count + 2 * GUARD,), GUARD_WORD, dtype=torch.int64, device="cuda"
        )
        self.words = self.word_base[GUARD : GUARD + count].view(capacity // 64, heads)
        self.words.fill_(-1)
        self.observed_base = torch.full_like(self.word_base, GUARD_WORD)
        self.observed = self.observed_base[GUARD : GUARD + count].view_as(self.words)
        self.enabled = torch.ones((1,), dtype=torch.int32, device="cuda")
        self.scales = torch.tensor(
            [1.0 if h % 2 == 0 else 1 / 512 for h in range(heads)],
            dtype=torch.float32,
            device="cuda",
        )
        offsets = torch.arange(slots * heads * 64, device="cuda").view(slots, heads, 64)
        self.source = ((offsets.remainder(13).float() - 6) / 8).to(dtype)
        self.source[::17, :, 0] = float("nan")
        self.source[3::19, :, 1] = float("inf")
        self.source[5::23, :, 2] = -float("inf")
        self.source[7::29, :, 3] = 480
        self.locations = (torch.arange(slots, device="cuda") * 7).remainder(capacity)
        if slots == 4:
            self.locations.copy_(torch.tensor([0, 63, -1, capacity], device="cuda"))
        else:
            self.locations[:2].copy_(torch.tensor([-1, capacity], device="cuda"))
        self.lengths = torch.full(
            (capacity // 64,), 64, dtype=torch.int32, device="cuda"
        )

    def layout(self):
        return dict(
            STRIDE_TOKEN=self.values.stride(0),
            STRIDE_HEAD=self.values.stride(1),
            STRIDE_CHANNEL=self.values.stride(2),
        )

    def bounds(self):
        assert tuple(self.values.shape) == (self.capacity, self.heads, 64)
        assert tuple(self.source.shape) == (self.slots, self.heads, 64)
        assert tuple(self.locations.shape) == (self.slots,)
        assert self.locations.dtype == self.words.dtype == torch.int64
        assert self.values.dtype == torch.uint8 and self.scales.dtype == torch.float32
        assert self.enabled.dtype == self.lengths.dtype == torch.int32
        assert self.source.dtype in (torch.bfloat16, torch.float32)
        assert (
            self.words.numel()
            == self.observed.numel()
            == self.capacity // 64 * self.heads
            <= 128
        )
        assert (
            self.locations.is_contiguous()
            and self.words.is_contiguous()
            and self.observed.is_contiguous()
        )
        assert tuple(self.scales.shape) == (self.heads,) and tuple(
            self.enabled.shape
        ) == (1,)
        assert tuple(self.lengths.shape) == (self.capacity // 64,)
        assert self.values.storage_offset() == 32
        strides = self.values.stride()
        assert (
            strides[1] > 63 * strides[2]
            and strides[0] > (self.heads - 1) * strides[1] + 63 * strides[2]
        )
        last = (
            32
            + (self.capacity - 1) * strides[0]
            + (self.heads - 1) * strides[1]
            + 63 * strides[2]
        )
        assert 0 <= last < self.value_base.numel()

    def decode(self, fused):
        self.bounds()
        grid = (self.slots, self.heads)
        compiled = [
            (
                kernels.invalidate_tokens[grid](
                    self.locations, self.words, self.capacity, self.heads, num_warps=1
                ),
                dict(kind="invalidate", grid=list(grid)),
            )
        ]
        compiled.append(
            (
                kernels.write_cast_tokens[grid](
                    self.source,
                    self.values,
                    self.scales,
                    self.locations,
                    self.words,
                    self.enabled,
                    *self.source.stride(),
                    **self.layout(),
                    CAPACITY=self.capacity,
                    HEADS=self.heads,
                    PUBLISH=fused,
                    num_warps=1,
                ),
                dict(kind="writer", grid=list(grid), publish=fused),
            )
        )
        if not fused:
            compiled.append(
                (
                    kernels.publish_stored_tokens[grid](
                        self.values,
                        self.locations,
                        self.words,
                        self.enabled,
                        **self.layout(),
                        CAPACITY=self.capacity,
                        HEADS=self.heads,
                        num_warps=1,
                    ),
                    dict(kind="stored", grid=list(grid)),
                )
            )
        compiled.append(self.read())
        return compiled

    def read(self):
        return (
            kernels.read_words[(1,)](
                self.words,
                self.enabled,
                self.observed,
                self.words.numel(),
                128,
                num_warps=1,
            ),
            dict(kind="reader", grid=[1]),
        )

    def bulk(self):
        self.bounds()
        compiled = kernels.publish_pages[(self.capacity // 64, self.heads)](
            self.values,
            self.lengths,
            self.words,
            self.enabled,
            **self.layout(),
            HEADS=self.heads,
            num_warps=4,
        )
        return [
            (compiled, dict(kind="bulk", grid=[self.capacity // 64, self.heads])),
            self.read(),
        ]

    def stored(self):
        self.bounds()
        compiled = kernels.publish_stored_tokens[(self.slots, self.heads)](
            self.values,
            self.locations,
            self.words,
            self.enabled,
            **self.layout(),
            CAPACITY=self.capacity,
            HEADS=self.heads,
            num_warps=1,
        )
        return [
            (compiled, dict(kind="stored", grid=[self.slots, self.heads])),
            self.read(),
        ]

    def check_guards(self):
        for tensor in (self.word_base, self.observed_base):
            actual = torch.cat((tensor[:GUARD], tensor[-GUARD:])).cpu()
            assert actual.tolist() == [GUARD_WORD] * (2 * GUARD)

    def inputs_digest(self):
        return {
            key: digest(getattr(self, key))
            for key in ("source", "locations", "scales", "enabled", "lengths")
        }

    def guard_words(self):
        return {
            key: torch.cat((getattr(self, key)[:GUARD], getattr(self, key)[-GUARD:]))
            .cpu()
            .tolist()
            for key in ("word_base", "observed_base")
        }


def decoded_state(fixture, state, before_values, before_words):
    fixture.check_guards()
    locations = fixture.locations.cpu().tolist()
    active = sorted({token for token in locations if 0 <= token < fixture.capacity})
    assert len(active) == sum(0 <= token < fixture.capacity for token in locations)
    rows = fixture.values[torch.tensor(active, device="cuda")].cpu().tolist()
    expected = [[int(value) & WORD_MASK for value in page] for page in before_words]
    enabled = bool(fixture.enabled.item())
    for token, heads in zip(active, rows, strict=True):
        for head, codes in enumerate(heads):
            page, bit = divmod(token, 64)
            expected[page][head] = publish_word(
                invalidate_word(expected[page][head], bit), bit, codes, enabled
            )
    expected = [[signed_word(word) for word in page] for page in expected]
    words, observed = fixture.words.cpu().tolist(), fixture.observed.cpu().tolist()
    assert words == expected and observed == (
        expected if enabled else [[0] * fixture.heads for _ in expected]
    )
    allowed = set()
    for token in active:
        for head in range(fixture.heads):
            allowed.update(
                address + 32
                for address in touched_bytes(
                    token,
                    head,
                    fixture.values.stride(),
                    fixture.capacity,
                    fixture.heads,
                )
            )
    after = fixture.value_base.cpu()
    changed = set(
        torch.nonzero(after != before_values, as_tuple=False).flatten().tolist()
    )
    assert changed <= allowed
    return dict(
        state=state,
        enabled=enabled,
        locations=locations,
        active_tokens=active,
        stored_rows=rows,
        pre_words=before_words,
        expected_words=expected,
        actual_words=words,
        observed_words=observed,
        changed_byte_count=len(changed),
        guard_bytes_exact=True,
        mutation_mask_exact=True,
        stored_codes_sha256=digest(fixture.values),
        inputs_sha256=fixture.inputs_digest(),
        before_bytes=byte_record(before_values),
        after_bytes=byte_record(after),
        guard_words=fixture.guard_words(),
    )


def case_output(label, states, native, fixture):
    root = Path(os.environ["CODEXA_REQ39_OUT"])
    phase = os.environ["CODEXA_REQ39_PHASE"]
    path = root / phase / (label + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists()
    record = dict(
        brief="v1 + Amendment1",
        label=label,
        slots=fixture.slots,
        heads=fixture.heads,
        capacity=fixture.capacity,
        source_dtype=str(fixture.dtype),
        strided=fixture.strided,
        value_strides=list(fixture.values.stride()),
        states=states,
        native=[native_record(compiled, root) for compiled in native],
        diagnostic_only=True,
        production_certificate_exists=False,
        nomination_allowed=False,
        concurrent_ordering_proved=False,
        completed=True,
    )
    with path.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    return record


def decode_case(slots, dtype, strided, *, heads=4, bounded=False):
    heads, capacity = (1, 64) if bounded else (heads, 256)
    candidate, control = [
        Fixture(slots, heads, dtype, strided, capacity) for _ in range(2)
    ]
    states, native = [], []
    graph = torch.cuda.CUDAGraph()

    def checked(state, replay=False):
        for key in ("source", "locations", "scales", "enabled"):
            getattr(control, key).copy_(getattr(candidate, key))
        before = candidate.value_base.cpu().clone()
        pre_words = candidate.words.cpu().tolist()
        inputs = candidate.inputs_digest()
        candidate.observed.fill_(GUARD_WORD)
        if replay:
            graph.replay()
        else:
            native.extend(candidate.decode(True))
        native.extend(control.decode(False))
        torch.cuda.synchronize()
        assert candidate.inputs_digest() == inputs
        torch.testing.assert_close(
            candidate.value_base, control.value_base, rtol=0, atol=0
        )
        torch.testing.assert_close(candidate.words, control.words, rtol=0, atol=0)
        torch.testing.assert_close(candidate.observed, control.observed, rtol=0, atol=0)
        control.check_guards()
        result = decoded_state(candidate, state, before, pre_words)
        result.update(
            control_bytes=byte_record(control.value_base),
            control_words=control.words.cpu().tolist(),
            control_observed=control.observed.cpu().tolist(),
            control_guard_words=control.guard_words(),
            inputs_before_sha256=inputs,
        )
        states.append(result)

    try:
        checked("eager")
        with torch.cuda.graph(graph):
            native.extend(candidate.decode(True))
        checked("graph-initial", True)
        active_slot = next(
            i
            for i, token in enumerate(candidate.locations.cpu().tolist())
            if 0 <= token < capacity
            and finite_codes(candidate.values[token, 0].cpu().tolist())
        )
        candidate.source.mul_(-0.25)
        candidate.source[active_slot, :, 49] = float("nan")
        candidate.scales.mul_(2)
        checked("graph-content", True)
        candidate.locations.copy_(torch.roll(candidate.locations, 1))
        checked("graph-locations", True)
        candidate.enabled.zero_()
        checked("graph-disable", True)
    finally:
        graph.reset()
    assert (
        len(states) == 5
        and states[2]["stored_codes_sha256"] != states[0]["stored_codes_sha256"]
    )
    assert states[2]["expected_words"] != states[1]["expected_words"]
    label = f"decode_{slots}_{heads}_{str(dtype).split('.')[-1]}_{int(strided)}_{int(bounded)}"
    return case_output(label, states, native, candidate)


def bulk_case(length, strided):
    candidate, control = [Fixture(256, 4, torch.bfloat16, strided) for _ in range(2)]
    codes = (
        (
            torch.arange(256, device="cuda")[:, None, None]
            + torch.arange(4, device="cuda")[None, :, None] * 17
        )
        .remainder(256)
        .to(torch.uint8)
    )
    candidate.values.copy_(codes.expand_as(candidate.values))
    candidate.lengths[1] = length
    candidate.locations.copy_(torch.arange(256, device="cuda"))
    states, native = [], []
    graph = torch.cuda.CUDAGraph()

    def checked(state, replay=False):
        control.values.copy_(candidate.values)
        control.lengths.copy_(candidate.lengths)
        control.enabled.copy_(candidate.enabled)
        indices = torch.arange(256, device="cuda")
        lengths = control.lengths[indices // 64]
        valid = (lengths >= 0) & (lengths <= 64) & (indices % 64 < lengths)
        control.locations.copy_(torch.where(valid, indices, -1))
        control.words.zero_()
        candidate.observed.fill_(GUARD_WORD)
        before = candidate.value_base.cpu().clone()
        inputs = candidate.inputs_digest()
        if replay:
            graph.replay()
        else:
            native.extend(candidate.bulk())
        native.extend(control.stored())
        torch.cuda.synchronize()
        assert candidate.inputs_digest() == inputs
        torch.testing.assert_close(candidate.words, control.words, rtol=0, atol=0)
        torch.testing.assert_close(candidate.observed, control.observed, rtol=0, atol=0)
        torch.testing.assert_close(candidate.value_base.cpu(), before, rtol=0, atol=0)
        candidate.check_guards()
        control.check_guards()
        raw = candidate.values.cpu().tolist()
        lengths = candidate.lengths.cpu().tolist()
        enabled = bool(candidate.enabled.item())
        expected = [
            [
                signed_word(
                    page_word(
                        [row[h] for row in raw[p * 64 : (p + 1) * 64]],
                        lengths[p],
                        enabled,
                    )
                )
                for h in range(4)
            ]
            for p in range(4)
        ]
        actual, observed = (
            candidate.words.cpu().tolist(),
            candidate.observed.cpu().tolist(),
        )
        assert expected == actual == observed
        states.append(
            dict(
                state=state,
                enabled=enabled,
                lengths=lengths,
                stored_rows=raw,
                expected_words=expected,
                actual_words=actual,
                observed_words=observed,
                guard_bytes_exact=True,
                mutation_mask_exact=True,
                inputs_sha256=inputs,
                inputs_before_sha256=inputs,
                before_bytes=byte_record(before),
                after_bytes=byte_record(candidate.value_base),
                guard_words=candidate.guard_words(),
                control_guard_words=control.guard_words(),
                control_words=control.words.cpu().tolist(),
                control_observed=control.observed.cpu().tolist(),
            )
        )

    try:
        checked("eager")
        with torch.cuda.graph(graph):
            native.extend(candidate.bulk())
        candidate.values[:64].zero_()
        candidate.values[63, :, 49] = 255
        checked("graph-content", True)
        candidate.enabled.zero_()
        checked("graph-disable", True)
    finally:
        graph.reset()
    return case_output(f"bulk_{length}_{int(strided)}", states, native, candidate)
