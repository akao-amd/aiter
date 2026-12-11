# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Admission of a persistent grid from its compiled code object and occupancy.

The register/LDS inequalities are necessary conditions. Only the driver's
occupancy query on the same binary/device can qualify a co-resident grid.
This module imports neither torch nor FlyDSL for CPU contract validation.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import asdict, dataclass


class ResourceRefusal(ValueError):
    """A candidate cannot safely launch a persistent grid."""


def _positive_int(name, value, *, allow_zero=False):
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ResourceRefusal(
            f"{name} must be a {'nonnegative' if allow_zero else 'positive'} integer"
        )
    return value


def _metadata_notes(blob: bytes):
    """Read AMDGPU metadata descriptors from an ELF64 little-endian code object."""
    if len(blob) < 64 or blob[:6] != b"\x7fELF\x02\x01":
        raise ResourceRefusal(
            "compiled kernel is not a little-endian ELF64 code object"
        )
    shoff = struct.unpack_from("<Q", blob, 40)[0]
    shsize, shcount = struct.unpack_from("<HH", blob, 58)
    if shsize < 64 or not shcount or shoff + shsize * shcount > len(blob):
        raise ResourceRefusal("code-object section table is absent or truncated")
    for i in range(shcount):
        header = shoff + i * shsize
        if struct.unpack_from("<I", blob, header + 4)[0] != 7:  # SHT_NOTE
            continue
        start, length = struct.unpack_from("<QQ", blob, header + 24)
        end = start + length
        if end > len(blob):
            raise ResourceRefusal("code-object note section is truncated")
        while start < end:
            if start + 12 > end:
                raise ResourceRefusal("code-object note header is truncated")
            namesz, descsz, kind = struct.unpack_from("<III", blob, start)
            name_start = start + 12
            desc_start = name_start + (namesz + 3) // 4 * 4
            next_note = desc_start + (descsz + 3) // 4 * 4
            if next_note > end:
                raise ResourceRefusal("code-object metadata descriptor is truncated")
            name = blob[name_start : name_start + namesz].rstrip(b"\0")
            if name == b"AMDGPU" and kind == 32:  # NT_AMDGPU_METADATA
                yield blob[desc_start : desc_start + descsz]
            start = next_note


@dataclass(frozen=True)
class CompiledResources:
    code_sha256: str
    kernel_name: str
    vgprs: int
    sgprs: int
    lds_bytes: int
    private_bytes: int
    wave_size: int
    block_threads: int
    dynamic_lds_bytes: int = 0

    def __post_init__(self):
        if len(self.code_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.code_sha256
        ):
            raise ResourceRefusal("compiled code SHA256 is missing or invalid")
        if not self.kernel_name:
            raise ResourceRefusal("compiled kernel name is missing")
        for name in (
            "vgprs",
            "sgprs",
            "lds_bytes",
            "private_bytes",
            "dynamic_lds_bytes",
        ):
            _positive_int(
                name, getattr(self, name), allow_zero=name not in ("vgprs", "sgprs")
            )
        _positive_int("block_threads", self.block_threads)
        if self.wave_size != 32 or self.block_threads % self.wave_size:
            raise ResourceRefusal("gfx1250 persistent blocks need whole wave32 waves")

    @classmethod
    def from_metadata(
        cls, blob, metadata, kernel_name, block_threads, dynamic_lds_bytes=0
    ):
        """Bind one metadata entry to the exact binary and launch geometry."""
        entries = [
            entry
            for entry in metadata.get("amdhsa.kernels", ())
            if entry.get(".name") == kernel_name
        ]
        if len(entries) != 1:
            raise ResourceRefusal(
                f"need exactly one metadata entry for {kernel_name!r}"
            )
        entry = entries[0]
        names = {
            "vgprs": ".vgpr_count",
            "sgprs": ".sgpr_count",
            "lds_bytes": ".group_segment_fixed_size",
            "private_bytes": ".private_segment_fixed_size",
            "wave_size": ".wavefront_size",
        }
        missing = [key for key in names.values() if key not in entry]
        if missing:
            raise ResourceRefusal(f"compiled metadata missing {', '.join(missing)}")
        maximum = entry.get(".max_flat_workgroup_size")
        if type(maximum) is not int or block_threads > maximum:
            raise ResourceRefusal(
                "launch block size exceeds or lacks compiled workgroup limit"
            )
        return cls(
            hashlib.sha256(blob).hexdigest(),
            kernel_name,
            **{name: entry[key] for name, key in names.items()},
            block_threads=block_threads,
            dynamic_lds_bytes=dynamic_lds_bytes,
        )

    @classmethod
    def from_code_object(cls, blob, kernel_name, block_threads, dynamic_lds_bytes=0):
        import msgpack

        notes = list(_metadata_notes(blob))
        if len(notes) != 1:
            raise ResourceRefusal("need exactly one AMDGPU metadata note")
        try:
            metadata = msgpack.unpackb(notes[0], raw=False)
        except (ValueError, msgpack.exceptions.UnpackException) as error:
            raise ResourceRefusal("cannot decode compiled AMDGPU metadata") from error
        if not isinstance(metadata, dict):
            raise ResourceRefusal("compiled AMDGPU metadata is not a map")
        return cls.from_metadata(
            blob, metadata, kernel_name, block_threads, dynamic_lds_bytes
        )


@dataclass(frozen=True)
class ResidencyProof:
    resources: CompiledResources
    device_index: int
    reported_units: int
    lds_bytes_per_unit: int
    blocks_per_unit: int
    cta_per_unit: int

    def __post_init__(self):
        _positive_int("device_index", self.device_index, allow_zero=True)
        for name in (
            "reported_units",
            "lds_bytes_per_unit",
            "blocks_per_unit",
            "cta_per_unit",
        ):
            _positive_int(name, getattr(self, name))
        if self.cta_per_unit not in (1, 2, 3):
            raise ResourceRefusal(
                "only CTA factors 1, 2, and 3 have a reviewed resource model"
            )
        # The imported wave32 model has four SIMDs with 1024 VGPR lanes each.
        waves = self.resources.block_threads // 32
        waves_per_simd = (self.cta_per_unit * waves + 3) // 4
        if self.resources.vgprs > 1024 // waves_per_simd:
            raise ResourceRefusal(
                "compiled VGPR allocation cannot fit the required resident waves"
                f" (vgprs {self.resources.vgprs} > {1024 // waves_per_simd})"
            )
        # The shared allocator requests 1024-byte alignment. Hardware occupancy
        # accounts for additional register/LDS allocation granules and SGPRs.
        lds = self.resources.lds_bytes + self.resources.dynamic_lds_bytes
        rounded_lds = (lds + 1023) // 1024 * 1024
        if self.cta_per_unit * rounded_lds > self.lds_bytes_per_unit:
            raise ResourceRefusal(
                "compiled LDS allocation cannot fit the required resident blocks"
            )
        if self.blocks_per_unit < self.cta_per_unit:
            raise ResourceRefusal(
                f"HIP occupancy {self.blocks_per_unit} < required {self.cta_per_unit} blocks/unit"
            )

    @property
    def resident_grid(self):
        return self.reported_units * self.cta_per_unit

    def validate_for(self, resources, device_index, cta_per_unit):
        if (resources, device_index, cta_per_unit) != (
            self.resources,
            self.device_index,
            self.cta_per_unit,
        ):
            raise ResourceRefusal(
                "residency evidence belongs to a different binary, device, or launch"
            )

    def manifest(self):
        return {**asdict(self), "resident_grid": self.resident_grid}
