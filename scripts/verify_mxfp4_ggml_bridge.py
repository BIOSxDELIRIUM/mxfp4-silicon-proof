#!/usr/bin/env python3
"""Bit-Exact Verifier for `MXFP4` / `NVFP4` -> `ggml-metal` Block Layout Bridge.

Verifies that both:
  1. Interleaved nibble layout (`qs[k]` -> low=el[2k], high=el[2k+1]) and
  2. `ggml` split-half nibble layout (`qs[0..15] & 0x0F` -> el[0..15], `qs[0..15] >> 4` -> el[16..31])
dequantized via the formally proved zero-LUT, zero-branch SWAR primitives (`mxfp4_swar_metal.py`)
match the exact rational IEEE-754 Binary16 RNE oracle bit-for-bit on BOTH ARM64 and live Apple Metal GPU.
"""
from __future__ import annotations

import ctypes
import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mxfp4_swar_metal as swar  # noqa: E402


def split_half_32_to_packed4(qs16: bytes) -> List[int]:
    """Repack 16 bytes of ggml split-half MXFP4 nibbles into 8 uint16 4-nibble SWAR groups.

    First 4 groups carry el[0..15] (low nibbles of qs[0..15]);
    Next 4 groups carry el[16..31] (high nibbles of qs[0..15]).
    Zero LUT, zero branches: pure bit-packing matching METAL_LLAMACPP_BRIDGE_SPEC.md §2.2.
    """
    assert len(qs16) == 16
    low_groups: List[int] = []
    high_groups: List[int] = []
    for base in range(0, 16, 4):
        b0, b1, b2, b3 = qs16[base], qs16[base + 1], qs16[base + 2], qs16[base + 3]
        lo = (b0 & 0xF) | ((b1 & 0xF) << 4) | ((b2 & 0xF) << 8) | ((b3 & 0xF) << 12)
        hi = ((b0 >> 4) & 0xF) | (((b1 >> 4) & 0xF) << 4) | (((b2 >> 4) & 0xF) << 8) | (((b3 >> 4) & 0xF) << 12)
        low_groups.append(lo)
        high_groups.append(hi)
    return low_groups + high_groups


def interleaved_32_to_packed4(qs16: bytes) -> List[int]:
    """Repack 16 bytes of interleaved MXFP4 nibbles into 8 uint16 4-nibble SWAR groups."""
    assert len(qs16) == 16
    return [qs16[i] | (qs16[i + 1] << 8) for i in range(0, 16, 2)]


def split_half_16_to_packed4(qs8: bytes) -> List[int]:
    """Repack 8 bytes of ggml split-half NVFP4 (16-element sub-block) into 4 uint16 SWAR groups."""
    assert len(qs8) == 8
    low_groups: List[int] = []
    high_groups: List[int] = []
    for base in (0, 4):
        b0, b1, b2, b3 = qs8[base], qs8[base + 1], qs8[base + 2], qs8[base + 3]
        low_groups.append((b0 & 0xF) | ((b1 & 0xF) << 4) | ((b2 & 0xF) << 8) | ((b3 & 0xF) << 12))
        high_groups.append(((b0 >> 4) & 0xF) | (((b1 >> 4) & 0xF) << 4) | (((b2 >> 4) & 0xF) << 8) | (((b3 >> 4) & 0xF) << 12))
    return low_groups + high_groups


def oracle_block_mxfp4(qs16: bytes, scale_e8m0: int, layout: str) -> List[int]:
    if layout == "interleaved":
        nibbles = [v for b in qs16 for v in (b & 0xF, (b >> 4) & 0xF)]
    elif layout == "split_half":
        nibbles = [b & 0xF for b in qs16] + [(b >> 4) & 0xF for b in qs16]
    else:
        raise ValueError(layout)
    return [swar.mxfp4_ref_fp16_rational(n, scale_e8m0) for n in nibbles]


def oracle_block_nvfp4(qs8: bytes, scale_e4m3: int, layout: str) -> List[int]:
    if layout == "interleaved":
        nibbles = [v for b in qs8 for v in (b & 0xF, (b >> 4) & 0xF)]
    elif layout == "split_half":
        nibbles = [b & 0xF for b in qs8] + [(b >> 4) & 0xF for b in qs8]
    else:
        raise ValueError(layout)
    return [swar.nvfp4_ref_fp16_rational(n, scale_e4m3) for n in nibbles]


def unpack64_to_4_fp16(val64: int) -> Tuple[int, int, int, int]:
    return (
        val64 & 0xFFFF,
        (val64 >> 16) & 0xFFFF,
        (val64 >> 32) & 0xFFFF,
        (val64 >> 48) & 0xFFFF,
    )


def main() -> int:
    rng = random.Random(20261122)

    mxfp4_scales = [0, 1, 99, 100, 101, 102, 103, 104, 113, 114, 127, 140, 143, 144, 254, 255]
    mxfp4_scales += [rng.randint(0, 255) for _ in range(48)]
    nvfp4_scales = [0x00, 0x01, 0x07, 0x08, 0x38, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF]
    nvfp4_scales += [rng.randint(0, 255) for _ in range(53)]

    mxfp4_blocks = [(bytes(rng.getrandbits(8) for _ in range(16)), sc) for sc in mxfp4_scales]
    nvfp4_blocks = [(bytes(rng.getrandbits(8) for _ in range(8)), sc) for sc in nvfp4_scales]

    mx_packed: List[int] = []
    mx_sc_arr: List[int] = []
    mx_expected: List[int] = []
    for layout in ("interleaved", "split_half"):
        for qs16, sc in mxfp4_blocks:
            groups = interleaved_32_to_packed4(qs16) if layout == "interleaved" else split_half_32_to_packed4(qs16)
            mx_packed.extend(groups)
            mx_sc_arr.extend([sc] * 8)
            mx_expected.extend(oracle_block_mxfp4(qs16, sc, layout))

    nv_packed: List[int] = []
    nv_sc_arr: List[int] = []
    nv_expected: List[int] = []
    for layout in ("interleaved", "split_half"):
        for qs8, sc in nvfp4_blocks:
            groups = (
                [qs8[i] | (qs8[i + 1] << 8) for i in range(0, 8, 2)]
                if layout == "interleaved"
                else split_half_16_to_packed4(qs8)
            )
            nv_packed.extend(groups)
            nv_sc_arr.extend([sc] * 4)
            nv_expected.extend(oracle_block_nvfp4(qs8, sc, layout))

    art = swar.compile_silicon_artifacts(build_dir=None)
    try:
        gpu_device = art.gpu_device_name
        mx_n = len(mx_packed)
        c_mx_packed = (ctypes.c_uint16 * mx_n)(*mx_packed)
        c_mx_scales = (ctypes.c_uint8 * mx_n)(*mx_sc_arr)
        c_mx_cpu = (ctypes.c_uint64 * mx_n)()
        art.c_lib.mxfp4_swar_unpack_batch(c_mx_packed, c_mx_scales, c_mx_cpu, mx_n, 0)
        mx_gpu_arr, _, _ = swar._dispatch_metal_batch(
            art, "mxfp4_swar_kernel", c_mx_packed, c_mx_scales, mx_n, bench_reps=0
        )
        mx_cpu_out = list(c_mx_cpu)
        mx_gpu_out = list(mx_gpu_arr)

        nv_n = len(nv_packed)
        c_nv_packed = (ctypes.c_uint16 * nv_n)(*nv_packed)
        c_nv_scales = (ctypes.c_uint8 * nv_n)(*nv_sc_arr)
        c_nv_cpu = (ctypes.c_uint64 * nv_n)()
        art.c_lib.nvfp4_swar_unpack_batch(c_nv_packed, c_nv_scales, c_nv_cpu, nv_n)
        nv_gpu_arr, _, _ = swar._dispatch_metal_batch(
            art, "nvfp4_swar_kernel", c_nv_packed, c_nv_scales, nv_n, bench_reps=0
        )
        nv_cpu_out = list(c_nv_cpu)
        nv_gpu_out = list(nv_gpu_arr)
    finally:
        art.cleanup()

    mx_cpu_lanes = [lane for w in mx_cpu_out for lane in unpack64_to_4_fp16(w)]
    mx_gpu_lanes = [lane for w in mx_gpu_out for lane in unpack64_to_4_fp16(w)]
    nv_cpu_lanes = [lane for w in nv_cpu_out for lane in unpack64_to_4_fp16(w)]
    nv_gpu_lanes = [lane for w in nv_gpu_out for lane in unpack64_to_4_fp16(w)]

    mx_cpu_err = sum(1 for a, b in zip(mx_cpu_lanes, mx_expected) if a != b)
    mx_gpu_err = sum(1 for a, b in zip(mx_gpu_lanes, mx_expected) if a != b)
    nv_cpu_err = sum(1 for a, b in zip(nv_cpu_lanes, nv_expected) if a != b)
    nv_gpu_err = sum(1 for a, b in zip(nv_gpu_lanes, nv_expected) if a != b)

    report = {
        "status": "PASS" if (mx_cpu_err == mx_gpu_err == nv_cpu_err == nv_gpu_err == 0) else "FAIL",
        "gpu_device": gpu_device,
        "layouts_verified": ["interleaved", "split_half"],
        "mxfp4_32elem_blocks": len(mxfp4_blocks) * 2,
        "mxfp4_fp16_lanes": len(mx_expected),
        "mxfp4_cpu_mismatches": mx_cpu_err,
        "mxfp4_gpu_mismatches": mx_gpu_err,
        "nvfp4_16elem_blocks": len(nvfp4_blocks) * 2,
        "nvfp4_fp16_lanes": len(nv_expected),
        "nvfp4_cpu_mismatches": nv_cpu_err,
        "nvfp4_gpu_mismatches": nv_gpu_err,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
