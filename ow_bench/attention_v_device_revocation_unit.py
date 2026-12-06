# SPDX-License-Identifier: MIT
# BRIEF v1 + Amendment1
"""Private native owner witness using the one-warp always-PV B14 attention producer."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import torch
import triton

from ow_bench.attention_v_device_owner import DeviceVOwner, OwnershipError
from ow_bench import attention_zero_v_prefetch_unit as unit


def storage_signature(tensor):
    storage = tensor.untyped_storage()
    return (
        str(tensor.device),
        str(tensor.dtype),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.storage_offset(),
        tensor.data_ptr(),
        storage.data_ptr(),
        storage.nbytes(),
        storage._cdata,
    )


class TorchRuntime:
    """Retain exact private backing, certificate and graph-loaded enable storage."""

    def __init__(self, f):
        self._v, self._words = f["call"]["v"], f["certificate"]
        assert self._v.is_cuda and self._words.device == self._v.device
        self._pool = torch.full((516,), 0xA5, dtype=torch.uint8, device=self._v.device)
        self._enable = self._pool[256:260].view(torch.int32)
        f["ownership_enable"] = self._enable
        self.log = []

    def signature(self):
        return tuple(storage_signature(t) for t in (self._v, self._words, self._enable))

    def write_enable(self, value):
        assert type(value) is int and value in (0, 1)
        self.log.append(("write", value))
        self._enable.fill_(value)

    def synchronize(self):
        torch.cuda.synchronize(self._v.device)
        self.log.append(("synchronized",))

    def verify_private_publication(self):
        # The private fixture owns all these bytes. This does not attest any
        # SGLang allocation/export history or authorize production startup.
        assert self._words.shape == (self._v.shape[0], 4)
        assert self._words.dtype == torch.int64 and self._words.is_contiguous()
        assert self._enable.shape == (1,) and self._enable.dtype == torch.int32
        for begin in range(0, self._v.shape[0], 512):
            chunk = self._v[begin : begin + 512]
            finite = torch.isfinite(chunk.float()).all(dim=3).all(dim=1)
            certified = self._words[begin : begin + 512] == -1
            assert bool((~certified | finite).all())
        self.log.append(("private-publication-verified",))

    def trusted_buffers(self):
        return self._v, self._words, self._enable

    def value_alias(self):
        # Device-wide completion has already occurred while holding the
        # submission lock. This check is diagnostic, not the ordering fence.
        assert int(self._enable.item()) == 0
        self.log.append(("alias-returned",))
        return self._v

    def is_capturing(self):
        return torch.cuda.is_current_stream_capturing()

    def guards(self):
        assert bool((self._pool[:256] == 0xA5).all())
        assert bool((self._pool[260:] == 0xA5).all())


def snapshot(captured, f):
    return {
        name: value.clone() if isinstance(value, torch.Tensor) else value
        for name, value in captured.items()
    } | {"output": f["call"]["out"].clone()}


def replay(owner, graph, stream, count=1):
    with owner.trusted_submission(), torch.cuda.stream(stream):
        for _ in range(count):
            graph.replay()


def validate_revocation(name, fmt, poison):
    """Capture while armed, revoke across streams, then mutate V through the alias."""
    assert triton.__version__ == "3.9.0"
    assert name in ("bounded", "primary", "secondary", "edge-strided")
    assert poison in ("full", "tail")
    spec = (
        unit.fixtures.Spec("owner-bounded", 168, 1, 64, 129, 8)
        if name == "bounded"
        else unit.SPECS[name]
    )
    if poison == "tail" and not spec.edges:
        # Keep served slot/context metadata while adding one partial last page.
        spec = (
            replace(spec, context=spec.context - 1)
            if spec.context > 64
            else replace(spec, context=65)
        )
    f = unit.fixtures.make_fixture(spec, 0, fmt)
    unit.certificate_storage(f)
    call = f["call"]
    assert call["sinks"] is not None
    call["sinks"].fill_(64)
    unit.publish(f, "valid")
    runtime = TorchRuntime(f)
    owner = DeviceVOwner(runtime)
    key = f"owner_{name}_{fmt}_{poison}"
    reference = unit.launch(f, False)
    with owner.trusted_submission():
        disabled = unit.launch(f, True)
    unit.write_check(f, key + "_disabled_finite", disabled, reference)
    owner.arm_private_fixture()
    with owner.trusted_submission():
        armed = unit.launch(f, True)
        unit.launch(f, True, snapshot=False)
    torch.cuda.synchronize()
    unit.write_check(f, key + "_armed_finite", armed, reference)
    graph = torch.cuda.CUDAGraph()
    reader = torch.cuda.Stream(device=call["v"].device)
    revoker = torch.cuda.Stream(device=call["v"].device)
    mutator = torch.cuda.Stream(device=call["v"].device)
    prior = torch.cuda.Event()
    changed = torch.cuda.Event()
    capture_export_rejected = False
    unit.fixtures.prelaunch(f)
    with owner.trusted_submission(capture=True), torch.cuda.graph(graph, stream=reader):
        captured = unit.launch(f, True, snapshot=False)
        try:
            owner.export()
        except OwnershipError:
            capture_export_rejected = True
    assert capture_export_rejected and owner.state == "armed"
    # The same captured graph retains flag/certificate/output pointers through
    # every state. No recapture or Python flag specialization follows export.
    try:
        replay(owner, graph, reader, 3)
        torch.cuda.synchronize()
        unit.write_check(f, key + "_armed_graph", snapshot(captured, f), reference)
        replay(owner, graph, reader, 3)
        with torch.cuda.stream(reader):
            prior.record()
        before_done = prior.query()
        log_start = len(runtime.log)
        with torch.cuda.stream(revoker):
            alias = owner.export()
        assert owner.state == "revoked" and alias is call["v"]
        assert prior.query(), "Prior reader must complete before alias return"
        assert runtime.log[log_start:] == [
            ("write", 0),
            ("synchronized",),
            ("alias-returned",),
        ]
        assert int(f["ownership_enable"].item()) == 0
        runtime.guards()
        row = 0 if name != "edge-strided" else (5 if poison == "tail" else 4)
        length = f["lengths"][row]
        assert length > 0
        column = (length - 1) // 64 if poison == "tail" else 0
        page = int(f["table_cpu"][row, column])
        token = 63 if poison == "tail" else 0
        assert poison != "tail" or length % 64 != 0
        original = alias[page, token, 0, 0].clone()
        # Deliberately leave the word stale-valid: only permanent revocation
        # makes a formerly captured graph safe against this untrusted write.
        assert int(f["certificate"][page, 0].item()) == -1
        with torch.cuda.stream(mutator):
            alias[page, token, 0, 0].fill_(float("nan"))
            changed.record()
        changed.synchronize()
        reference_nan = unit.launch(f, False)
        with torch.cuda.stream(reader):
            reader.wait_event(changed)
        replay(owner, graph, reader, 3)
        torch.cuda.synchronize()
        actual_nan = snapshot(captured, f)
        unit.write_check(
            f, key + "_revoked_stale_nan", actual_nan, reference_nan, nonfinite=True
        )
        assert int(f["certificate"][page, 0].item()) == -1
        with torch.cuda.stream(mutator):
            alias[page, token, 0, 0].copy_(original)
            changed.record()
        changed.synchronize()
        reference_restored = unit.launch(f, False)
        replay(owner, graph, reader, 3)
        torch.cuda.synchronize()
        unit.write_check(
            f, key + "_restored_revoked", snapshot(captured, f), reference_restored
        )
        try:
            owner.arm_private_fixture()
        except OwnershipError:
            pass
        else:
            raise AssertionError("Owner revived after writable alias escaped")
        assert owner.export() is alias and int(f["ownership_enable"].item()) == 0
        runtime.guards()
        record = dict(
            brief="v1 + Amendment1",
            completed=True,
            key=key,
            captured_while_enabled=True,
            capture_export_rejected=capture_export_rejected,
            prior_reader_done_before_export=before_done,
            prior_reader_done_after_export=prior.query(),
            captured_graph_recaptures=0,
            captured_device_flag_disabled=True,
            stale_valid_word_after_nan=True,
            permanent_revoke=True,
            alias_same_backing=True,
            current_length=length,
            slots=spec.slots,
            split=spec.split,
            poison=poison,
            format=fmt,
            recorded_phases=5,
            ownership_log=runtime.log,
            producer_source_sha256=hashlib.sha256(
                Path(unit.__file__)
                .with_name("attention_zero_v_prefetch_kernel.py")
                .read_bytes()
            ).hexdigest(),
            production_ownership_migration=False,
            production_startup_gate=False,
            benchmark_only=True,
            nomination_allowed=False,
        )
        directory = Path(os.environ["CODEXA_REQ47_OUT"]) / (
            os.environ["CODEXA_REQ47_PHASE"] + "_ownership"
        )
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / (key + ".json")).open("x") as output:
            json.dump(record, output, indent=2)
            output.write("\n")
    finally:
        graph.reset()
