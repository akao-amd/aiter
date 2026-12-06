# SPDX-License-Identifier: MIT
# opt_weekend BRIEF v1 + Amendment1
"""Read retained bytes and native artifacts for the private certificate unit."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

WORD_MASK = (1 << 64) - 1
GUARD_WORD = 0x123456789ABCDEF


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def tests():
    cpu = "ow_bench/test_attention_v_certificate_cpu.py::"
    gpu = "ow_bench/test_attention_v_certificate_gpu.py::"
    cpu_ids = {cpu + f"test_all_e4m3fn_codes[{code}]" for code in range(256)}
    cpu_ids |= {
        cpu + f"test_each_bit_stored_publication[{code}-{token}]"
        for code, token in itertools.product((0, 126, 127, 128, 254, 255), range(64))
    }
    cpu_ids |= {
        cpu + f"test_bulk_tail_and_unknown_lengths[{length}]"
        for length in range(-1, 66)
    }
    cpu_ids.add(cpu + "test_nonfinite_overwrite_and_reuse")
    cpu_ids |= {
        cpu + f"test_address_plan_and_masked_locations[{strided}-{heads}]"
        for strided, heads in itertools.product((False, True), (1, 4, 8))
    }
    first = {gpu + "test_gpu_bounded_stored_readback"}
    gpu_ids = first | {
        gpu
        + f"test_gpu_decode_stored_codes_and_live_graph[{heads}-{strided}-dtype{dtype}-{slots}]"
        for heads, strided, dtype, slots in itertools.product(
            (4, 8), (False, True), (0, 1), (8, 48, 168)
        )
    }
    gpu_ids |= {
        gpu
        + f"test_gpu_bulk_all_codes_unknown_tails_and_live_graph[{strided}-{length}]"
        for strided, length in itertools.product((False, True), (-1, 0, 1, 63, 64, 65))
    }
    assert len(cpu_ids) == 714 and len(gpu_ids) == 37
    return {"first_test.xml": first, "cpu.xml": cpu_ids, "pytest.xml": gpu_ids}


def check_xml(path, expected):
    cases = ET.parse(path).findall(".//testcase")
    ids = [
        c.attrib["classname"].replace(".", "/") + ".py::" + c.attrib["name"]
        for c in cases
    ]
    assert len(ids) == len(set(ids)) == len(expected) and set(ids) == expected
    assert not any(
        c.find(tag) is not None
        for c in cases
        for tag in ("failure", "error", "skipped")
    )
    return dict(tests=len(ids), sha256=sha(path.read_bytes()))


def byte_payload(root, record):
    assert set(record) == {"sha256", "size"}
    assert re.fullmatch("[0-9a-f]{64}", record["sha256"])
    raw = (root / "bytes" / (record["sha256"] + ".bin")).read_bytes()
    assert len(raw) == record["size"] and sha(raw) == record["sha256"]
    return raw


def signed(word):
    return word if word < (1 << 63) else word - (1 << 64)


def stored_rows(raw, tokens, heads, strides):
    return [
        [
            [
                raw[32 + token * strides[0] + head * strides[1] + d * strides[2]]
                for d in range(64)
            ]
            for head in range(heads)
        ]
        for token in tokens
    ]


def check_state(root, row, state):
    heads, capacity, strides = row["heads"], row["capacity"], row["value_strides"]
    pages = capacity // 64
    enabled = state["enabled"]
    assert type(enabled) is bool
    assert state["guard_bytes_exact"] is state["mutation_mask_exact"] is True
    guard = {key: [GUARD_WORD] * 16 for key in ("word_base", "observed_base")}
    assert state["guard_words"] == state["control_guard_words"] == guard
    assert state["inputs_before_sha256"] == state["inputs_sha256"]
    assert set(state["inputs_sha256"]) == {
        "source",
        "locations",
        "scales",
        "enabled",
        "lengths",
    }
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in state["inputs_sha256"].values())
    before, after = [
        byte_payload(root, state[key]) for key in ("before_bytes", "after_bytes")
    ]
    assert len(before) == len(after) == 64 + capacity * strides[0]
    if row["label"].startswith("decode_"):
        tokens = state["locations"]
        assert len(tokens) == row["slots"] and all(type(t) is int for t in tokens)
        active = sorted(t for t in tokens if 0 <= t < capacity)
        assert len(active) == len(set(active)) and active == state["active_tokens"]
        rows = stored_rows(after, active, heads, strides)
        assert rows == state["stored_rows"]
        expected = state["pre_words"]
        assert len(expected) == pages and all(len(page) == heads for page in expected)
        assert all(
            type(w) is int and -(1 << 63) <= w < (1 << 63) for p in expected for w in p
        )
        expected = [[w & WORD_MASK for w in page] for page in expected]
        allowed = set()
        for token, head_rows in zip(active, rows, strict=True):
            page, bit = divmod(token, 64)
            for head, codes in enumerate(head_rows):
                expected[page][head] &= ~(1 << bit)
                if enabled and all(code not in (127, 255) for code in codes):
                    expected[page][head] |= 1 << bit
                allowed.update(
                    32 + token * strides[0] + head * strides[1] + d * strides[2]
                    for d in range(64)
                )
        changed = {
            i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b
        }
        assert changed <= allowed and len(changed) == state["changed_byte_count"]
        assert byte_payload(root, state["control_bytes"]) == after
        assert (
            sha(
                bytes(
                    code
                    for token in stored_rows(after, range(capacity), heads, strides)
                    for head in token
                    for code in head
                )
            )
            == state["stored_codes_sha256"]
        )
    else:
        assert before == after
        rows = stored_rows(after, range(capacity), heads, strides)
        assert rows == state["stored_rows"]
        lengths = state["lengths"]
        assert len(lengths) == pages and all(type(length) is int for length in lengths)
        expected = [
            [
                (
                    sum(
                        1 << t
                        for t in range(lengths[p])
                        if all(code not in (127, 255) for code in rows[p * 64 + t][h])
                    )
                    if enabled and 0 <= lengths[p] <= 64
                    else 0
                )
                for h in range(heads)
            ]
            for p in range(pages)
        ]
    expected = [[signed(word) for word in page] for page in expected]
    observed = expected if enabled else [[0] * heads for _ in range(pages)]
    assert (
        expected
        == state["expected_words"]
        == state["actual_words"]
        == state["control_words"]
    )
    assert observed == state["observed_words"] == state["control_observed"]


def check_native(root, row, triton_version=None):
    counts, files = Counter(), set()
    for entry in row["native"]:
        context = entry["context"]
        kind, publish = context["kind"], context.get("publish")
        counts[kind, publish] += 1
        names = {
            "writer": "write_cast_tokens",
            "stored": "publish_stored_tokens",
            "invalidate": "invalidate_tokens",
            "bulk": "publish_pages",
            "reader": "read_words",
        }
        assert entry["name"] == names[kind]
        grid = [1] if kind == "reader" else [row["slots"], row["heads"]]
        if kind == "bulk":
            grid = [row["capacity"] // 64, row["heads"]]
        assert context["grid"] == grid
        if kind == "writer":
            assert type(publish) is bool and set(context) == {"kind", "grid", "publish"}
        else:
            assert set(context) == {"kind", "grid"}
        hashes = entry["payload_sha256"]
        assert set(hashes) == {
            "ttir",
            "ttgir",
            "llir",
            "amdgcn",
            "hsaco",
            "metadata.json",
        }
        assert sha(json.dumps(hashes, sort_keys=True).encode()) == entry["bundle"]
        payloads = {}
        for key, digest in hashes.items():
            assert re.fullmatch("[0-9a-f]{64}", digest)
            path = root / "native" / entry["bundle"] / (entry["name"] + "." + key)
            raw = path.read_bytes()
            assert sha(raw) == digest
            payloads[key] = raw
            files.add(str(path.relative_to(root)))
        assembly = payloads["amdgcn"].decode()
        assert "gfx1250" in assembly and "define" in payloads["llir"].decode()
        metadata = json.loads(payloads["metadata.json"])
        assert metadata["name"] == entry["name"] and metadata["arch"] == "gfx1250"
        assert metadata["backend_name"] == "hip" and metadata["warp_size"] == 32
        assert metadata["num_warps"] == (4 if kind == "bulk" else 1)
        assert metadata["num_ctas"] == 1 and metadata["num_stages"] > 0
        if triton_version is not None:
            assert metadata["triton_version"] == triton_version
        resources = entry["resources"]
        assert metadata["shared"] == resources["shared"]
        assert metadata["global_scratch_size"] == resources["scratch"]
        for key in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count"):
            assert resources[key] == int(
                re.search(r"\." + key + r":\s*(\d+)", assembly)[1]
            )
        for key, directive in (("private", "private"), ("static_shared", "group")):
            assert resources[key] == int(
                re.search(
                    r"\.amdhsa_" + directive + r"_segment_fixed_size\s+(\d+)", assembly
                )[1]
            )
        assert 0 <= resources["static_shared"] <= resources["shared"]
        assert all(
            resources[key] == 0
            for key in ("scratch", "private", "vgpr_spill_count", "sgpr_spill_count")
        )
        ops = re.findall(r"^\s+(\w*atomic\w*)\b", assembly, re.M)
        want = (
            ("and" if kind == "invalidate" else "or")
            if kind in ("stored", "invalidate") or publish
            else None
        )
        assert ops == entry["atomic_ops"]
        assert bool(ops) is bool(want)
        if want:
            assert all(op.endswith("_" + want + "_b64") for op in ops)
    expected = (
        {
            ("invalidate", None): 7,
            ("writer", True): 2,
            ("writer", False): 5,
            ("stored", None): 5,
            ("reader", None): 7,
        }
        if row["label"].startswith("decode_")
        else {("bulk", None): 2, ("stored", None): 3, ("reader", None): 5}
    )
    assert counts == expected
    return files


def check_case(root, path):
    row = json.loads(path.read_text())
    assert row["brief"] == "v1 + Amendment1" and row["label"] == path.stem
    assert row["completed"] is row["diagnostic_only"] is True
    assert (
        row["production_certificate_exists"]
        is row["nomination_allowed"]
        is row["concurrent_ordering_proved"]
        is False
    )
    if row["label"].startswith("decode_"):
        _, slots, heads, dtype, strided, bounded = row["label"].split("_")
        assert row["slots"] == int(slots) and row["heads"] == int(heads)
        assert row["source_dtype"] == "torch." + dtype
        capacity = 64 if bounded == "1" else 256
        states = [
            "eager",
            "graph-initial",
            "graph-content",
            "graph-locations",
            "graph-disable",
        ]
    else:
        _, length, strided = row["label"].split("_")
        capacity = 256
        assert (
            row["slots"] == 256
            and row["heads"] == 4
            and row["source_dtype"] == "torch.bfloat16"
        )
        assert all(s["lengths"] == [64, int(length), 64, 64] for s in row["states"])
        states = ["eager", "graph-content", "graph-disable"]
    assert row["capacity"] == capacity and row["strided"] is bool(int(strided))
    channel = 2 if row["strided"] else 1
    head = 64 * channel + (11 if row["strided"] else 0)
    assert row["value_strides"] == [
        row["heads"] * head + (17 if row["strided"] else 0),
        head,
        channel,
    ]
    assert [s["state"] for s in row["states"]] == states
    assert [s["enabled"] for s in row["states"]] == [True] * (len(states) - 1) + [False]
    for state in row["states"]:
        check_state(root, row, state)
    if row["label"].startswith("decode_"):
        snapshots = row["states"]
        assert (
            snapshots[2]["stored_codes_sha256"] != snapshots[0]["stored_codes_sha256"]
        )
        assert snapshots[2]["expected_words"] != snapshots[1]["expected_words"]
        assert (
            snapshots[3]["locations"]
            == snapshots[2]["locations"][-1:] + snapshots[2]["locations"][:-1]
        )
    return row, check_native(root, row, triton_version="3.9.0")


def review(root, aiter_pin, sglang_pin, runner_sha256, source_root):
    identity = json.loads((root / "runtime_identity.json").read_text())
    assert identity["brief"] == "v1 + Amendment1"
    assert identity["aiter_head"] == aiter_pin and identity["sglang_head"] == sglang_pin
    assert identity["runner_sha256"] == runner_sha256
    assert identity["arch"] == "gfx1250" and identity["triton_version"] == "3.9.0"
    assert identity["device_count"] == 1 and identity["twin_busy"] == "0"
    assert (
        identity["diagnostic_only"] is True and identity["nomination_allowed"] is False
    )
    files = {
        "attention_v_certificate_" + name
        for name in ("kernels.py", "spec.py", "unit.py", "result.py")
    }
    files |= {
        "test_attention_v_certificate_cpu.py",
        "test_attention_v_certificate_gpu.py",
    }
    assert set(identity["source_hashes"]) == {"ow_bench/" + name for name in files}
    for name, digest in identity["source_hashes"].items():
        assert sha((source_root / name).read_bytes()) == digest
    xml = {name: check_xml(root / name, expected) for name, expected in tests().items()}
    bounded = {"decode_4_1_bfloat16_1_1"}
    full = bounded | {
        f"decode_{slots}_{heads}_{dtype}_{strided}_0"
        for slots, heads, dtype, strided in itertools.product(
            (8, 48, 168), (4, 8), ("bfloat16", "float32"), (0, 1)
        )
    }
    full |= {
        f"bulk_{length}_{strided}"
        for length, strided in itertools.product((-1, 0, 1, 63, 64, 65), (0, 1))
    }
    records, native_files = [], set()
    for stage, expected in (("first", bounded), ("full", full)):
        paths = sorted((root / stage).glob("*.json"))
        assert {p.stem for p in paths} == expected
        for path in paths:
            row, files = check_case(root, path)
            native_files |= files
            records.append(
                dict(
                    stage=stage,
                    label=row["label"],
                    states=len(row["states"]),
                    native=len(row["native"]),
                    sha256=sha(path.read_bytes()),
                )
            )
    assert {
        str(p.relative_to(root)) for p in (root / "native").rglob("*") if p.is_file()
    } == native_files
    assert len(records) == 38 and sum(r["states"] for r in records) == 166
    assert sum(r["native"] for r in records) == 796
    return dict(
        brief="v1 + Amendment1",
        completed=True,
        diagnostic_only=True,
        production_certificate_exists=False,
        concurrent_ordering_proved=False,
        energy_measured=False,
        nomination_allowed=False,
        identity=identity,
        xml=xml,
        cases=records,
        state_records=166,
        native_records=796,
        processor_sha256=sha(Path(__file__).read_bytes()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--aiter-pin", required=True)
    parser.add_argument("--sglang-pin", required=True)
    parser.add_argument("--runner-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(
        args.root, args.aiter_pin, args.sglang_pin, args.runner_sha256, args.source_root
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("CERTIFICATE_UNIT_COMPLETE")


if __name__ == "__main__":
    main()
