#!/usr/bin/env python3
"""Zero-LUT, Zero-Branch 64-Bit SWAR `MXFP4` & `NVFP4` Silicon Engine (ARM64 + Apple M5 Pro Metal).

Emits, compiles, disassembles, and executes on live Apple Silicon hardware:
  1. Exact rational (`fractions.Fraction`) IEEE-754-2019 Binary16 `roundTiesToEven` (RNE) oracle
     for OCP MX v1.0 `MXFP4` (`E2M1 x E8M0 -> Binary16`) and `NVFP4` (`E2M1 x FP8-E4M3 -> Binary16`),
     cross-checked bit-for-bit against the pure bitwise circuit mirrored from `Mxfp4Spec.lean`.
  2. Standalone C99/ARM64 branchless 64-bit SWAR shared library compiled with
     `/usr/bin/clang -O3 -arch arm64 -shared` and audited via `/usr/bin/otool -tv` to verify
     ZERO branch instructions and ZERO LUT / memory-load / SIMD-table instructions.
  3. Apple Metal Shading Language (`.metal`) compute kernels compiled with `xcrun metal` +
     `xcrun metallib` to `.metallib` and dispatched on the live Apple M5 Pro GPU via an Objective-C
     Metal bridge (`.dylib` + `ctypes`, zero PyObjC dependency).
  4. Exhaustive bit-exact sweeps across 100% of scalar `(nibble, scale)` states (`4,096` `MXFP4` +
     `4,096` `NVFP4`) and `>= 65,536` (`131,072` per format = `262,144` total) packed 4-lane
     `uint64_t` blocks (`1,048,576` unpacked Binary16 lanes) on both ARM64 `.dylib` and M5 Pro GPU.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

FP16_CANONICAL_QNAN: int = 0x7E00
FP16_POS_ZERO: int = 0x0000
FP16_NEG_ZERO: int = 0x8000
FP16_POS_INF: int = 0x7C00
FP16_NEG_INF: int = 0xFC00

# Exact OCP MX v1.0 Table 4 magnitudes for 3-bit E2M1 magnitude code (0..7)
E2M1_EXACT_MAGNITUDES: Tuple[Fraction, ...] = (
    Fraction(0, 1),
    Fraction(1, 2),
    Fraction(1, 1),
    Fraction(3, 2),
    Fraction(2, 1),
    Fraction(3, 1),
    Fraction(4, 1),
    Fraction(6, 1),
)

# Exact ARM64 branch and memory-load / LUT instruction families forbidden inside SWAR unpackers
ARM64_BRANCH_MNEMONICS: frozenset[str] = frozenset(
    {
        "b",
        "bl",
        "br",
        "blr",
        "braa",
        "brab",
        "blraa",
        "blrab",
        "cbz",
        "cbnz",
        "tbz",
        "tbnz",
    }
)
ARM64_LOAD_OR_LUT_PREFIXES: Tuple[str, ...] = (
    "ld",
    "adr",
    "tbl",
    "tbx",
)


def encode_fraction_to_binary16_rne(sign: int, mag: Fraction) -> int:
    """Encode exact non-negative rational `mag` with `sign in {0, 1}` into IEEE-754 Binary16 RNE."""
    if sign not in (0, 1):
        raise ValueError(f"sign must be 0 or 1, got {sign!r}")
    if mag < 0:
        raise ValueError(f"mag must be non-negative, got {mag!r}")
    sign_bit = 0x8000 if sign else 0x0000
    if mag == 0:
        return sign_bit

    # IEEE-754 Binary16 RNE overflow threshold: (2 - 2^-11) * 2^15 = 65520
    if mag >= Fraction(65520, 1):
        return sign_bit | 0x7C00

    # Binary16 subnormal quantum is 2^-24; normal threshold is 2^-14
    min_normal = Fraction(1, 1 << 14)
    if mag < min_normal:
        # Subnormal / underflow RNE: round mag / 2^-24 = mag * 2^24 to nearest integer, ties to even
        scaled = mag * (1 << 24)
        q = scaled.numerator // scaled.denominator
        rem = scaled - q
        half = Fraction(1, 2)
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
        # Note: if q == 1024 (0x0400), sign_bit | 0x0400 is the exact smallest normal Binary16
        return sign_bit | int(q)

    # Normal Binary16: find integer unbiased_exp in [-14 .. 15] with 1 <= mag / 2^e < 2
    num, den = mag.numerator, mag.denominator
    unbiased_exp = (num.bit_length() - 1) - (den.bit_length() - 1)
    pow2 = Fraction(1 << unbiased_exp, 1) if unbiased_exp >= 0 else Fraction(1, 1 << (-unbiased_exp))
    if mag < pow2:
        unbiased_exp -= 1
        pow2 /= 2
    elif mag >= pow2 * 2:
        unbiased_exp += 1
        pow2 *= 2

    # Significand in [1024, 2048): round (mag / pow2) * 1024 to nearest integer, ties to even
    scaled_sig = (mag / pow2) * 1024
    sig_int = scaled_sig.numerator // scaled_sig.denominator
    rem = scaled_sig - sig_int
    half = Fraction(1, 2)
    if rem > half or (rem == half and (sig_int & 1) == 1):
        sig_int += 1
    if sig_int == 2048:
        sig_int = 1024
        unbiased_exp += 1
        if unbiased_exp > 15:
            return sign_bit | 0x7C00

    biased_exp = unbiased_exp + 15
    return sign_bit | (biased_exp << 10) | (int(sig_int) & 0x03FF)


def mxfp4_ref_fp16_rational(nibble: int, scale: int) -> int:
    """First-principles rational OCP MX v1.0 `MXFP4` (`E2M1 x E8M0 -> Binary16`) oracle."""
    n = nibble & 0xF
    u = scale & 0xFF
    if u == 0xFF:
        return FP16_CANONICAL_QNAN
    sign = (n >> 3) & 1
    mag_elem = E2M1_EXACT_MAGNITUDES[n & 0x7]
    if mag_elem == 0:
        return FP16_NEG_ZERO if sign else FP16_POS_ZERO
    scale_pow = Fraction(1 << (u - 127), 1) if u >= 127 else Fraction(1, 1 << (127 - u))
    return encode_fraction_to_binary16_rne(sign, mag_elem * scale_pow)


def nvfp4_ref_fp16_rational(nibble: int, scale: int) -> int:
    """First-principles rational `NVFP4` (`E2M1 x FP8-E4M3 -> Binary16`) oracle."""
    n = nibble & 0xF
    u = scale & 0xFF
    abs_sc = u & 0x7F
    if abs_sc == 0x7F:
        return FP16_CANONICAL_QNAN
    sign_out = ((n >> 3) & 1) ^ ((u >> 7) & 1)
    mag_elem = E2M1_EXACT_MAGNITUDES[n & 0x7]
    if mag_elem == 0 or abs_sc == 0:
        return FP16_NEG_ZERO if sign_out else FP16_POS_ZERO
    e_sc = (abs_sc >> 3) & 0xF
    m_sc = abs_sc & 0x7
    if e_sc == 0:
        mag_scale = Fraction(m_sc, 1 << 9)
    else:
        scale_pow = Fraction(1 << (e_sc - 10), 1) if e_sc >= 10 else Fraction(1, 1 << (10 - e_sc))
        mag_scale = Fraction(8 + m_sc, 1) * scale_pow
    return encode_fraction_to_binary16_rne(sign_out, mag_elem * mag_scale)


def swar_bcast16_py(v: int) -> int:
    """Python mirror of `swarBcast16` in `Mxfp4Spec.lean`."""
    v &= 0xFFFF
    v2 = v | (v << 16)
    return (v2 | (v2 << 32)) & 0xFFFF_FFFF_FFFF_FFFF


def swar_mask16_py(bit_per_lane: int) -> int:
    """Python mirror of `swarMask16` in `Mxfp4Spec.lean`."""
    hi = (bit_per_lane << 15) & 0xFFFF_FFFF_FFFF_FFFF
    return (((hi - bit_per_lane) & 0xFFFF_FFFF_FFFF_FFFF) | hi) & 0xFFFF_FFFF_FFFF_FFFF


def mxfp4_swar_unpack4_py(packed4: int, scale: int) -> int:
    """Exact Python 64-bit mirror of `mxfp4SwarUnpack4` in `Mxfp4Spec.lean`."""
    mask64 = 0xFFFF_FFFF_FFFF_FFFF
    rep16 = 0x0001_0001_0001_0001
    x0 = packed4 & 0xFFFF
    x1 = (x0 | (x0 << 24)) & 0x0000_00FF_0000_00FF
    x = (x1 | (x1 << 12)) & 0x000F_000F_000F_000F

    b0 = x & rep16
    b1 = (x >> 1) & rep16
    b2 = (x >> 2) & rep16
    low2 = x & 0x0003_0003_0003_0003
    m2 = swar_mask16_py(b2)
    m21 = swar_mask16_py(b2 & b1)
    hi_base = ((b0 | 0x0002_0002_0002_0002) << 1) & mask64
    v = (low2 & (~m2 & mask64)) | (hi_base & m2)
    mag2x = (v & (~m21 & mask64)) | (((v << 1) & mask64) & m21)

    u64 = scale & 0xFF
    signs = ((x & 0x0008_0008_0008_0008) << 12) & mask64
    mag = x & 0x0007_0007_0007_0007
    nz_bit = ((mag + 0x0007_0007_0007_0007) >> 3) & rep16
    nz_mask = swar_mask16_py(nz_bit)
    e = (x >> 1) & 0x0003_0003_0003_0003
    e_nz = ((e + 0x0003_0003_0003_0003) >> 2) & rep16
    f = x & e_nz
    p = (e + swar_bcast16_py(u64)) & mask64

    is_norm_or_ovf = swar_mask16_py(((p + swar_bcast16_py(512 - 114)) >> 9) & rep16)
    is_ovf = swar_mask16_py(((p + swar_bcast16_py(512 - 144)) >> 9) & rep16)
    norm_exp = (((p + 0x018F_018F_018F_018F) & 0x001F_001F_001F_001F) << 10) & mask64
    norm_lanes = norm_exp | ((f << 9) & mask64)

    in_sub_l = (((u64 + 408) >> 9) & 1) & (((625 - u64) >> 9) & 1)
    mask_sub_l = (0 - in_sub_l) & mask64
    shl = (u64 - 104) & 15
    sub_l = ((mag2x << shl) & mask64) & mask_sub_l

    in_sub_r = (((u64 + 412) >> 9) & 1) & (((615 - u64) >> 9) & 1)
    mask_sub_r = (0 - in_sub_r) & mask64
    shr = ((103 - u64) & 3) + 1
    q = (mag2x >> shr) & 0x000F_000F_000F_000F
    rem_mask = swar_bcast16_py((1 << shr) - 1)
    half_val = 1 << (shr - 1)
    rem = mag2x & rem_mask
    tie_adj = (rem + (q & rep16)) & mask64
    round_up = ((tie_adj + swar_bcast16_py(15 - half_val)) >> 4) & rep16
    sub_r = ((q + round_up) & mask64) & mask_sub_r
    sub_lanes = sub_l | sub_r

    finite_mag = (sub_lanes & (~is_norm_or_ovf & mask64)) | (norm_lanes & is_norm_or_ovf)
    mag_or_inf = (finite_mag & (~is_ovf & mask64)) | (0x7C00_7C00_7C00_7C00 & is_ovf)
    finite_or_inf = signs | (mag_or_inf & nz_mask)
    is_nan = (u64 + 1) >> 8
    nan_mask = (0 - is_nan) & mask64
    return (finite_or_inf & (~nan_mask & mask64)) | (0x7E00_7E00_7E00_7E00 & nan_mask)


# Precomputed rational scalar & byte-pair reference tables (used ONLY as test oracle, NEVER in silicon)
MXFP4_SCALAR_ORACLE: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(mxfp4_ref_fp16_rational(nib, sc) for nib in range(16)) for sc in range(256)
)
NVFP4_SCALAR_ORACLE: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(nvfp4_ref_fp16_rational(nib, sc) for nib in range(16)) for sc in range(256)
)


def _build_pair_oracle(scalar_tbl: Tuple[Tuple[int, ...], ...]) -> Tuple[Tuple[int, ...], ...]:
    rows: List[Tuple[int, ...]] = []
    for sc in range(256):
        s_row = scalar_tbl[sc]
        rows.append(tuple(s_row[b & 0xF] | (s_row[(b >> 4) & 0xF] << 16) for b in range(256)))
    return tuple(rows)


_MXFP4_PAIR_ORACLE = _build_pair_oracle(MXFP4_SCALAR_ORACLE)
_NVFP4_PAIR_ORACLE = _build_pair_oracle(NVFP4_SCALAR_ORACLE)


def mxfp4_ref_unpack4_u64(packed4: int, scale: int) -> int:
    """Reference 4-lane packed `uint64_t` oracle for `MXFP4`."""
    row = _MXFP4_PAIR_ORACLE[scale & 0xFF]
    return row[packed4 & 0xFF] | (row[(packed4 >> 8) & 0xFF] << 32)


def nvfp4_ref_unpack4_u64(packed4: int, scale: int) -> int:
    """Reference 4-lane packed `uint64_t` oracle for `NVFP4`."""
    row = _NVFP4_PAIR_ORACLE[scale & 0xFF]
    return row[packed4 & 0xFF] | (row[(packed4 >> 8) & 0xFF] << 32)


# ---------------------------------------------------------------------------
# Standalone C99 / ARM64 Branchless Zero-LUT 64-Bit SWAR Source
# ---------------------------------------------------------------------------

C99_SWAR_SOURCE: str = r"""
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#define SWAR_ALWAYS_INLINE static inline __attribute__((always_inline))

SWAR_ALWAYS_INLINE uint64_t swar_bcast16(uint64_t v) {
    uint64_t v2 = v | (v << 16);
    return v2 | (v2 << 32);
}

SWAR_ALWAYS_INLINE uint64_t swar_mask16(uint64_t bit_per_lane) {
    uint64_t hi = bit_per_lane << 15;
    return (hi - bit_per_lane) | hi;
}

SWAR_ALWAYS_INLINE uint64_t swar_ge9(uint64_t lanes, uint64_t threshold) {
    const uint64_t rep16 = swar_bcast16(0x0001ULL);
    return ((lanes + swar_bcast16(512ULL - threshold)) >> 9) & rep16;
}

SWAR_ALWAYS_INLINE uint64_t swar_spread4(uint16_t packed4) {
    const uint64_t m_byte = ((uint64_t)0x00FFULL << 32) | 0x00FFULL;
    const uint64_t m_nib = swar_bcast16(0x000FULL);
    uint64_t x0 = (uint64_t)packed4;
    uint64_t x1 = (x0 | (x0 << 24)) & m_byte;
    return (x1 | (x1 << 12)) & m_nib;
}

SWAR_ALWAYS_INLINE uint64_t swar_decode_mag2x(uint64_t x) {
    const uint64_t rep16 = swar_bcast16(0x0001ULL);
    uint64_t b0 = x & rep16;
    uint64_t b1 = (x >> 1) & rep16;
    uint64_t b2 = (x >> 2) & rep16;
    uint64_t low2 = x & swar_bcast16(0x0003ULL);
    uint64_t m2 = swar_mask16(b2);
    uint64_t m21 = swar_mask16(b2 & b1);
    uint64_t hi_base = (b0 | swar_bcast16(0x0002ULL)) << 1;
    uint64_t v = (low2 & ~m2) | (hi_base & m2);
    return (v & ~m21) | ((v << 1) & m21);
}

SWAR_ALWAYS_INLINE uint64_t mxfp4_swar_core(uint16_t packed4, uint8_t scale, uint64_t xor_mask_mut) {
    const uint64_t rep16 = swar_bcast16(0x0001ULL);
    uint64_t x = swar_spread4(packed4);
    uint64_t mag2x = swar_decode_mag2x(x);
    uint64_t u64 = (uint64_t)scale;

    uint64_t signs = (x & swar_bcast16(0x0008ULL)) << 12;
    uint64_t mag = x & swar_bcast16(0x0007ULL);
    uint64_t nz_bit = ((mag + swar_bcast16(0x0007ULL)) >> 3) & rep16;
    uint64_t nz_mask = swar_mask16(nz_bit) ^ xor_mask_mut;

    uint64_t e = (x >> 1) & swar_bcast16(0x0003ULL);
    uint64_t e_nz = ((e + swar_bcast16(0x0003ULL)) >> 2) & rep16;
    uint64_t f = x & e_nz;

    uint64_t p = e + swar_bcast16(u64);
    uint64_t is_norm_or_ovf = swar_mask16(swar_ge9(p, 114ULL));
    uint64_t is_ovf = swar_mask16(swar_ge9(p, 144ULL));

    uint64_t norm_exp = ((p + swar_bcast16(0x018FULL)) & swar_bcast16(0x001FULL)) << 10;
    uint64_t norm_lanes = norm_exp | (f << 9);

    uint64_t in_sub_l = (((u64 + 408ULL) >> 9) & 1ULL) & (((625ULL - u64) >> 9) & 1ULL);
    uint64_t mask_sub_l = 0ULL - in_sub_l;
    uint64_t shl = (u64 - 104ULL) & 15ULL;
    uint64_t sub_l = (mag2x << shl) & mask_sub_l;

    uint64_t in_sub_r = (((u64 + 412ULL) >> 9) & 1ULL) & (((615ULL - u64) >> 9) & 1ULL);
    uint64_t mask_sub_r = 0ULL - in_sub_r;
    uint64_t shr = ((103ULL - u64) & 3ULL) + 1ULL;
    uint64_t q = (mag2x >> shr) & swar_bcast16(0x000FULL);
    uint64_t rem_mask = swar_bcast16((1ULL << shr) - 1ULL);
    uint64_t half_val = 1ULL << (shr - 1ULL);
    uint64_t rem = mag2x & rem_mask;
    uint64_t tie_adj = rem + (q & rep16);
    uint64_t round_up = ((tie_adj + swar_bcast16(15ULL - half_val)) >> 4) & rep16;
    uint64_t sub_r = (q + round_up) & mask_sub_r;
    uint64_t sub_lanes = sub_l | sub_r;

    uint64_t finite_mag = (sub_lanes & ~is_norm_or_ovf) | (norm_lanes & is_norm_or_ovf);
    uint64_t inf_lanes = swar_bcast16(0x7C00ULL);
    uint64_t mag_or_inf = (finite_mag & ~is_ovf) | (inf_lanes & is_ovf);
    uint64_t finite_or_inf = signs | (mag_or_inf & nz_mask);

    uint64_t is_nan = (u64 + 1ULL) >> 8;
    uint64_t nan_mask = 0ULL - is_nan;
    return (finite_or_inf & ~nan_mask) | (swar_bcast16(0x7E00ULL) & nan_mask);
}

SWAR_ALWAYS_INLINE uint64_t nvfp4_swar_core(uint16_t packed4, uint8_t scale) {
    const uint64_t rep16 = swar_bcast16(0x0001ULL);
    uint64_t x = swar_spread4(packed4);
    uint64_t mag2x = swar_decode_mag2x(x);
    uint64_t u64 = (uint64_t)scale;

    uint64_t s_sc_bit = (u64 >> 7) & 1ULL;
    uint64_t signs_elem = (x & swar_bcast16(0x0008ULL)) << 12;
    uint64_t signs_scale = swar_bcast16(s_sc_bit << 15);
    uint64_t signs_out = signs_elem ^ signs_scale;

    uint64_t abs_sc = u64 & 0x7FULL;
    uint64_t e_sc = (abs_sc >> 3) & 0x0FULL;
    uint64_t m_sc = abs_sc & 0x07ULL;
    uint64_t e_sc_nz = (e_sc + 15ULL) >> 4;
    uint64_t sig4 = m_sc | (e_sc_nz << 3);
    uint64_t e_sc_eff = e_sc + (1ULL - e_sc_nz);

    uint64_t m0 = 0ULL - (sig4 & 1ULL);
    uint64_t m1 = 0ULL - ((sig4 >> 1) & 1ULL);
    uint64_t m2 = 0ULL - ((sig4 >> 2) & 1ULL);
    uint64_t m3 = 0ULL - ((sig4 >> 3) & 1ULL);
    uint64_t prod = (mag2x & m0) + ((mag2x << 1) & m1) + ((mag2x << 2) & m2) + ((mag2x << 3) & m3);

    uint64_t ge16 = swar_ge9(prod, 16ULL);
    uint64_t m_ge16 = swar_mask16(ge16);
    uint64_t p1 = (prod & m_ge16) | ((prod << 4) & ~m_ge16);
    uint64_t msb1 = ge16 << 2;

    uint64_t ge64 = swar_ge9(p1, 64ULL);
    uint64_t m_ge64 = swar_mask16(ge64);
    uint64_t p2 = (p1 & m_ge64) | ((p1 << 2) & ~m_ge64);
    uint64_t msb2 = msb1 | (ge64 << 1);

    uint64_t ge128 = swar_ge9(p2, 128ULL);
    uint64_t m_ge128 = swar_mask16(ge128);
    uint64_t p3 = (p2 & m_ge128) | ((p2 << 1) & ~m_ge128);
    uint64_t msb = msb2 | ge128;

    uint64_t mant10 = (p3 << 3) & swar_bcast16(0x03FFULL);
    uint64_t fp16_exp = (swar_bcast16(e_sc_eff + 4ULL) + msb) << 10;

    uint64_t mag = x & swar_bcast16(0x0007ULL);
    uint64_t elem_nz = ((mag + swar_bcast16(0x0007ULL)) >> 3) & rep16;
    uint64_t sc_nz = (abs_sc + 127ULL) >> 7;
    uint64_t active_mask = swar_mask16(elem_nz & swar_bcast16(sc_nz));
    uint64_t finite_lanes = signs_out | ((fp16_exp | mant10) & active_mask);

    uint64_t is_nan = (abs_sc + 1ULL) >> 7;
    uint64_t nan_mask = 0ULL - is_nan;
    return (finite_lanes & ~nan_mask) | (swar_bcast16(0x7E00ULL) & nan_mask);
}

__attribute__((noinline, visibility("default")))
uint64_t mxfp4_swar_unpack4_u64(uint16_t packed4, uint8_t scale) {
    return mxfp4_swar_core(packed4, scale, 0ULL);
}

__attribute__((noinline, visibility("default")))
uint64_t nvfp4_swar_unpack4_u64(uint16_t packed4, uint8_t scale) {
    return nvfp4_swar_core(packed4, scale);
}

__attribute__((visibility("default")))
void mxfp4_swar_unpack_batch(
    const uint16_t *packed4,
    const uint8_t *scales,
    uint64_t *out64,
    size_t count,
    uint64_t xor_mask_mut
) {
    for (size_t i = 0; i < count; ++i) {
        out64[i] = mxfp4_swar_core(packed4[i], scales[i], xor_mask_mut);
    }
}

__attribute__((visibility("default")))
void nvfp4_swar_unpack_batch(
    const uint16_t *packed4,
    const uint8_t *scales,
    uint64_t *out64,
    size_t count
) {
    for (size_t i = 0; i < count; ++i) {
        out64[i] = nvfp4_swar_core(packed4[i], scales[i]);
    }
}

__attribute__((visibility("default")))
double mxfp4_swar_bench_seconds(
    const uint16_t *packed4,
    const uint8_t *scales,
    uint64_t *out64,
    size_t count,
    uint32_t reps
) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_UPTIME_RAW, &t0);
    for (uint32_t r = 0; r < reps; ++r) {
        for (size_t i = 0; i < count; ++i) {
            out64[i] = mxfp4_swar_core(packed4[i], scales[i], 0ULL);
        }
        __asm__ volatile("" : : "r"(out64) : "memory");
    }
    clock_gettime(CLOCK_UPTIME_RAW, &t1);
    double sec = (double)(t1.tv_sec - t0.tv_sec);
    double nsec = (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    return sec + nsec;
}
"""

# ---------------------------------------------------------------------------
# Apple Metal Shading Language (`.metal`) Compute Kernel Source
# ---------------------------------------------------------------------------

METAL_KERNEL_SOURCE: str = r"""
#include <metal_stdlib>
using namespace metal;

inline ulong swar_bcast16(ulong v) {
    ulong v2 = v | (v << 16);
    return v2 | (v2 << 32);
}

inline ulong swar_mask16(ulong bit_per_lane) {
    ulong hi = bit_per_lane << 15;
    return (hi - bit_per_lane) | hi;
}

inline ulong swar_ge9(ulong lanes, ulong threshold) {
    const ulong rep16 = swar_bcast16(0x0001UL);
    return ((lanes + swar_bcast16(512UL - threshold)) >> 9) & rep16;
}

inline ulong swar_spread4(ushort packed4) {
    const ulong m_byte = (ulong(0x00FFUL) << 32) | 0x00FFUL;
    const ulong m_nib = swar_bcast16(0x000FUL);
    ulong x0 = ulong(packed4);
    ulong x1 = (x0 | (x0 << 24)) & m_byte;
    return (x1 | (x1 << 12)) & m_nib;
}

inline ulong swar_decode_mag2x(ulong x) {
    const ulong rep16 = swar_bcast16(0x0001UL);
    ulong b0 = x & rep16;
    ulong b1 = (x >> 1) & rep16;
    ulong b2 = (x >> 2) & rep16;
    ulong low2 = x & swar_bcast16(0x0003UL);
    ulong m2 = swar_mask16(b2);
    ulong m21 = swar_mask16(b2 & b1);
    ulong hi_base = (b0 | swar_bcast16(0x0002UL)) << 1;
    ulong v = (low2 & ~m2) | (hi_base & m2);
    return (v & ~m21) | ((v << 1) & m21);
}

inline ulong mxfp4_swar_unpack4_metal(ushort packed4, uchar scale, ulong xor_mask_mut) {
    const ulong rep16 = swar_bcast16(0x0001UL);
    ulong x = swar_spread4(packed4);
    ulong mag2x = swar_decode_mag2x(x);
    ulong u64 = ulong(scale);

    ulong signs = (x & swar_bcast16(0x0008UL)) << 12;
    ulong mag = x & swar_bcast16(0x0007UL);
    ulong nz_bit = ((mag + swar_bcast16(0x0007UL)) >> 3) & rep16;
    ulong nz_mask = swar_mask16(nz_bit) ^ xor_mask_mut;

    ulong e = (x >> 1) & swar_bcast16(0x0003UL);
    ulong e_nz = ((e + swar_bcast16(0x0003UL)) >> 2) & rep16;
    ulong f = x & e_nz;

    ulong p = e + swar_bcast16(u64);
    ulong is_norm_or_ovf = swar_mask16(swar_ge9(p, 114UL));
    ulong is_ovf = swar_mask16(swar_ge9(p, 144UL));

    ulong norm_exp = ((p + swar_bcast16(0x018FUL)) & swar_bcast16(0x001FUL)) << 10;
    ulong norm_lanes = norm_exp | (f << 9);

    ulong in_sub_l = (((u64 + 408UL) >> 9) & 1UL) & (((625UL - u64) >> 9) & 1UL);
    ulong mask_sub_l = 0UL - in_sub_l;
    ulong shl = (u64 - 104UL) & 15UL;
    ulong sub_l = (mag2x << shl) & mask_sub_l;

    ulong in_sub_r = (((u64 + 412UL) >> 9) & 1UL) & (((615UL - u64) >> 9) & 1UL);
    ulong mask_sub_r = 0UL - in_sub_r;
    ulong shr = ((103UL - u64) & 3UL) + 1UL;
    ulong q = (mag2x >> shr) & swar_bcast16(0x000FUL);
    ulong rem_mask = swar_bcast16((1UL << shr) - 1UL);
    ulong half_val = 1UL << (shr - 1UL);
    ulong rem = mag2x & rem_mask;
    ulong tie_adj = rem + (q & rep16);
    ulong round_up = ((tie_adj + swar_bcast16(15UL - half_val)) >> 4) & rep16;
    ulong sub_r = (q + round_up) & mask_sub_r;
    ulong sub_lanes = sub_l | sub_r;

    ulong finite_mag = (sub_lanes & ~is_norm_or_ovf) | (norm_lanes & is_norm_or_ovf);
    ulong inf_lanes = swar_bcast16(0x7C00UL);
    ulong mag_or_inf = (finite_mag & ~is_ovf) | (inf_lanes & is_ovf);
    ulong finite_or_inf = signs | (mag_or_inf & nz_mask);

    ulong is_nan = (u64 + 1UL) >> 8;
    ulong nan_mask = 0UL - is_nan;
    return (finite_or_inf & ~nan_mask) | (swar_bcast16(0x7E00UL) & nan_mask);
}

inline ulong nvfp4_swar_unpack4_metal(ushort packed4, uchar scale) {
    const ulong rep16 = swar_bcast16(0x0001UL);
    ulong x = swar_spread4(packed4);
    ulong mag2x = swar_decode_mag2x(x);
    ulong u64 = ulong(scale);

    ulong s_sc_bit = (u64 >> 7) & 1UL;
    ulong signs_elem = (x & swar_bcast16(0x0008UL)) << 12;
    ulong signs_scale = swar_bcast16(s_sc_bit << 15);
    ulong signs_out = signs_elem ^ signs_scale;

    ulong abs_sc = u64 & 0x7FUL;
    ulong e_sc = (abs_sc >> 3) & 0x0FUL;
    ulong m_sc = abs_sc & 0x07UL;
    ulong e_sc_nz = (e_sc + 15UL) >> 4;
    ulong sig4 = m_sc | (e_sc_nz << 3);
    ulong e_sc_eff = e_sc + (1UL - e_sc_nz);

    ulong m0 = 0UL - (sig4 & 1UL);
    ulong m1 = 0UL - ((sig4 >> 1) & 1UL);
    ulong m2 = 0UL - ((sig4 >> 2) & 1UL);
    ulong m3 = 0UL - ((sig4 >> 3) & 1UL);
    ulong prod = (mag2x & m0) + ((mag2x << 1) & m1) + ((mag2x << 2) & m2) + ((mag2x << 3) & m3);

    ulong ge16 = swar_ge9(prod, 16UL);
    ulong m_ge16 = swar_mask16(ge16);
    ulong p1 = (prod & m_ge16) | ((prod << 4) & ~m_ge16);
    ulong msb1 = ge16 << 2;

    ulong ge64 = swar_ge9(p1, 64UL);
    ulong m_ge64 = swar_mask16(ge64);
    ulong p2 = (p1 & m_ge64) | ((p1 << 2) & ~m_ge64);
    ulong msb2 = msb1 | (ge64 << 1);

    ulong ge128 = swar_ge9(p2, 128UL);
    ulong m_ge128 = swar_mask16(ge128);
    ulong p3 = (p2 & m_ge128) | ((p2 << 1) & ~m_ge128);
    ulong msb = msb2 | ge128;

    ulong mant10 = (p3 << 3) & swar_bcast16(0x03FFUL);
    ulong fp16_exp = (swar_bcast16(e_sc_eff + 4UL) + msb) << 10;

    ulong mag = x & swar_bcast16(0x0007UL);
    ulong elem_nz = ((mag + swar_bcast16(0x0007UL)) >> 3) & rep16;
    ulong sc_nz = (abs_sc + 127UL) >> 7;
    ulong active_mask = swar_mask16(elem_nz & swar_bcast16(sc_nz));
    ulong finite_lanes = signs_out | ((fp16_exp | mant10) & active_mask);

    ulong is_nan = (abs_sc + 1UL) >> 7;
    ulong nan_mask = 0UL - is_nan;
    return (finite_lanes & ~nan_mask) | (swar_bcast16(0x7E00UL) & nan_mask);
}

kernel void mxfp4_swar_kernel(
    device const ushort *packed4 [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device ulong *out64 [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    constant ulong &xor_mask_mut [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        out64[gid] = mxfp4_swar_unpack4_metal(packed4[gid], scales[gid], xor_mask_mut);
    }
}

kernel void nvfp4_swar_kernel(
    device const ushort *packed4 [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device ulong *out64 [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    constant ulong &unused_mut [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        out64[gid] = nvfp4_swar_unpack4_metal(packed4[gid], scales[gid]);
    }
}
"""

# ---------------------------------------------------------------------------
# Objective-C Metal Runner Helper `.dylib` (Zero PyObjC Dependency)
# ---------------------------------------------------------------------------

OBJC_METAL_BRIDGE_SOURCE: str = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static void copy_err(char *buf, size_t buf_len, NSString *msg) {
    if (!buf || buf_len == 0) return;
    const char *cstr = msg ? [msg UTF8String] : "unknown metal error";
    if (!cstr) cstr = "unknown metal error";
    strncpy(buf, cstr, buf_len - 1);
    buf[buf_len - 1] = '\0';
}

__attribute__((visibility("default")))
int mxfp4_metal_device_name(char *buf, size_t buf_len) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            copy_err(buf, buf_len, @"MTLCreateSystemDefaultDevice returned nil");
            return -1;
        }
        const char *name = [[dev name] UTF8String];
        if (!name) name = "Unknown Metal GPU";
        if (buf && buf_len > 0) {
            strncpy(buf, name, buf_len - 1);
            buf[buf_len - 1] = '\0';
        }
        return 0;
    }
}

__attribute__((visibility("default")))
int mxfp4_metal_dispatch_unpack(
    const char *metallib_path,
    const char *kernel_name,
    const uint16_t *packed4,
    const uint8_t *scales,
    uint64_t *out64,
    uint32_t count,
    uint64_t xor_mask_mut,
    uint32_t bench_reps,
    double *gpu_sec_out,
    double *wall_sec_out,
    char *err_buf,
    size_t err_len
) {
    @autoreleasepool {
        if (count == 0) return 0;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            copy_err(err_buf, err_len, @"No Metal GPU device available");
            return -1;
        }
        NSError *err = nil;
        NSString *libPath = [NSString stringWithUTF8String:metallib_path];
        NSURL *libURL = [NSURL fileURLWithPath:libPath];
        id<MTLLibrary> lib = [dev newLibraryWithURL:libURL error:&err];
        if (!lib) {
            copy_err(err_buf, err_len, [err localizedDescription]);
            return -2;
        }
        NSString *kName = [NSString stringWithUTF8String:kernel_name];
        id<MTLFunction> fn = [lib newFunctionWithName:kName];
        if (!fn) {
            copy_err(err_buf, err_len, @"Kernel function not found in metallib");
            return -3;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            copy_err(err_buf, err_len, [err localizedDescription]);
            return -4;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            copy_err(err_buf, err_len, @"Failed to create MTLCommandQueue");
            return -5;
        }

        id<MTLBuffer> bufPacked = [dev newBufferWithBytes:packed4
                                                   length:(NSUInteger)count * sizeof(uint16_t)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufScales = [dev newBufferWithBytes:scales
                                                   length:(NSUInteger)count * sizeof(uint8_t)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufOut = [dev newBufferWithLength:(NSUInteger)count * sizeof(uint64_t)
                                                options:MTLResourceStorageModeShared];
        if (!bufPacked || !bufScales || !bufOut) {
            copy_err(err_buf, err_len, @"Failed to allocate Metal shared buffers");
            return -6;
        }

        NSUInteger tgWidth = [pso maxTotalThreadsPerThreadgroup];
        if (tgWidth > 256) tgWidth = 256;
        MTLSize gridSize = MTLSizeMake((NSUInteger)count, 1, 1);
        MTLSize tgSize = MTLSizeMake(tgWidth, 1, 1);

        // Execute 1 verification / warmup pass first
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bufPacked offset:0 atIndex:0];
            [enc setBuffer:bufScales offset:0 atIndex:1];
            [enc setBuffer:bufOut offset:0 atIndex:2];
            [enc setBytes:&count length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&xor_mask_mut length:sizeof(uint64_t) atIndex:4];
            [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                copy_err(err_buf, err_len, [[cmd error] localizedDescription]);
                return -7;
            }
            if (bench_reps == 0) {
                if (gpu_sec_out) *gpu_sec_out = [cmd GPUEndTime] - [cmd GPUStartTime];
                if (wall_sec_out) *wall_sec_out = [cmd GPUEndTime] - [cmd GPUStartTime];
            }
        }

        if (bench_reps > 0) {
            struct timespec t0, t1;
            clock_gettime(CLOCK_UPTIME_RAW, &t0);
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            for (uint32_t r = 0; r < bench_reps; ++r) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bufPacked offset:0 atIndex:0];
                [enc setBuffer:bufScales offset:0 atIndex:1];
                [enc setBuffer:bufOut offset:0 atIndex:2];
                [enc setBytes:&count length:sizeof(uint32_t) atIndex:3];
                [enc setBytes:&xor_mask_mut length:sizeof(uint64_t) atIndex:4];
                [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
                [enc endEncoding];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            clock_gettime(CLOCK_UPTIME_RAW, &t1);
            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                copy_err(err_buf, err_len, [[cmd error] localizedDescription]);
                return -8;
            }
            double wall = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
            double gpu_hw = [cmd GPUEndTime] - [cmd GPUStartTime];
            if (gpu_sec_out) *gpu_sec_out = gpu_hw;
            if (wall_sec_out) *wall_sec_out = wall;
        }

        memcpy(out64, [bufOut contents], (size_t)count * sizeof(uint64_t));
        return 0;
    }
}
"""


@dataclass
class CompiledSiliconArtifacts:
    """Holds compiled temporary ARM64 `.dylib`, Metal `.metallib`, and Objective-C bridge `.dylib`."""

    build_dir: Path
    c_dylib_path: Path
    metallib_path: Path
    objc_bridge_path: Path
    c_lib: ctypes.CDLL
    metal_lib: ctypes.CDLL
    gpu_device_name: str
    owns_build_dir: bool = True

    def cleanup(self) -> None:
        if self.owns_build_dir and self.build_dir.exists():
            shutil.rmtree(self.build_dir, ignore_errors=True)


def compile_silicon_artifacts(build_dir: Optional[Path] = None) -> CompiledSiliconArtifacts:
    """Compile C99 ARM64 SWAR `.dylib`, Metal `.metallib`, and Objective-C Metal bridge `.dylib`."""
    owns = build_dir is None
    work = Path(tempfile.mkdtemp(prefix="mxfp4_silicon_")) if build_dir is None else Path(build_dir)
    work.mkdir(parents=True, exist_ok=True)

    c_src = work / "mxfp4_swar.c"
    c_dylib = work / "libmxfp4_swar.dylib"
    c_src.write_text(C99_SWAR_SOURCE, encoding="utf-8")

    proc_c = subprocess.run(
        [
            "/usr/bin/clang",
            "-O3",
            "-arch",
            "arm64",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            str(c_src),
            "-o",
            str(c_dylib),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_c.returncode != 0:
        raise RuntimeError(f"C99 ARM64 dylib compile failed:\n{proc_c.stderr}")

    metal_src = work / "mxfp4_kernels.metal"
    air_path = work / "mxfp4_kernels.air"
    metallib_path = work / "mxfp4_kernels.metallib"
    metal_src.write_text(METAL_KERNEL_SOURCE, encoding="utf-8")

    proc_air = subprocess.run(
        ["xcrun", "metal", "-O3", "-c", str(metal_src), "-o", str(air_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_air.returncode != 0:
        raise RuntimeError(f"xcrun metal compile failed:\n{proc_air.stderr}")

    proc_lib = subprocess.run(
        ["xcrun", "metallib", str(air_path), "-o", str(metallib_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_lib.returncode != 0:
        raise RuntimeError(f"xcrun metallib link failed:\n{proc_lib.stderr}")

    objc_src = work / "metal_bridge.m"
    objc_dylib = work / "libmetal_bridge.dylib"
    objc_src.write_text(OBJC_METAL_BRIDGE_SOURCE, encoding="utf-8")

    proc_objc = subprocess.run(
        [
            "/usr/bin/clang",
            "-O3",
            "-arch",
            "arm64",
            "-fobjc-arc",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-shared",
            str(objc_src),
            "-o",
            str(objc_dylib),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_objc.returncode != 0:
        raise RuntimeError(f"Objective-C Metal bridge compile failed:\n{proc_objc.stderr}")

    c_lib = ctypes.CDLL(str(c_dylib))
    c_lib.mxfp4_swar_unpack4_u64.argtypes = [ctypes.c_uint16, ctypes.c_uint8]
    c_lib.mxfp4_swar_unpack4_u64.restype = ctypes.c_uint64
    c_lib.nvfp4_swar_unpack4_u64.argtypes = [ctypes.c_uint16, ctypes.c_uint8]
    c_lib.nvfp4_swar_unpack4_u64.restype = ctypes.c_uint64
    c_lib.mxfp4_swar_unpack_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]
    c_lib.mxfp4_swar_unpack_batch.restype = None
    c_lib.nvfp4_swar_unpack_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    c_lib.nvfp4_swar_unpack_batch.restype = None
    c_lib.mxfp4_swar_bench_seconds.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    c_lib.mxfp4_swar_bench_seconds.restype = ctypes.c_double

    metal_lib = ctypes.CDLL(str(objc_dylib))
    metal_lib.mxfp4_metal_device_name.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    metal_lib.mxfp4_metal_device_name.restype = ctypes.c_int
    metal_lib.mxfp4_metal_dispatch_unpack.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    metal_lib.mxfp4_metal_dispatch_unpack.restype = ctypes.c_int

    name_buf = ctypes.create_string_buffer(256)
    rc = metal_lib.mxfp4_metal_device_name(name_buf, 256)
    if rc != 0:
        raise RuntimeError(f"Failed to query Metal GPU device: {name_buf.value.decode('utf-8', 'replace')}")

    return CompiledSiliconArtifacts(
        build_dir=work,
        c_dylib_path=c_dylib,
        metallib_path=metallib_path,
        objc_bridge_path=objc_dylib,
        c_lib=c_lib,
        metal_lib=metal_lib,
        gpu_device_name=name_buf.value.decode("utf-8", "replace"),
        owns_build_dir=owns,
    )


def audit_arm64_disassembly(c_dylib_path: Path) -> Dict[str, Any]:
    """Disassemble ARM64 `.dylib` via `/usr/bin/otool -tv` and verify zero branches & zero LUT loads
    in standalone SWAR symbols, plus zero LUT/table-addressing ops in batch symbols."""
    proc = subprocess.run(
        ["/usr/bin/otool", "-tv", str(c_dylib_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"otool -tv failed:\n{proc.stderr}")

    standalone_symbols = ("_mxfp4_swar_unpack4_u64", "_nvfp4_swar_unpack4_u64")
    batch_symbols = ("_mxfp4_swar_unpack_batch", "_nvfp4_swar_unpack_batch")
    tracked_symbols = standalone_symbols + batch_symbols
    functions: Dict[str, List[str]] = {}
    current_sym: Optional[str] = None
    label_re = re.compile(r"^(_[A-Za-z0-9_]+):\s*$")
    insn_re = re.compile(r"^[0-9a-fA-F]+\s+([a-zA-Z0-9_.]+)(?:\s+(.*))?$")

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        m_lbl = label_re.match(line)
        if m_lbl:
            lbl = m_lbl.group(1)
            current_sym = lbl if lbl in tracked_symbols else None
            if current_sym is not None:
                functions[current_sym] = []
            continue
        if current_sym is not None:
            m_in = insn_re.match(line)
            if m_in:
                mnem = m_in.group(1).lower()
                functions[current_sym].append(mnem)

    report: Dict[str, Any] = {
        "symbols": {},
        "batch_lut_audit": {},
        "zero_branches": True,
        "zero_lut_loads": True,
        "scope_note": (
            "Zero-branch and zero-memory-load audit applies to standalone ARM64 SWAR symbols "
            "(_mxfp4_swar_unpack4_u64, _nvfp4_swar_unpack4_u64); batch symbols are additionally "
            "verified to contain zero LUT/constant-pool instructions (adr/adrp/tbl/tbx); Metal "
            "compute kernels include grid-bounds guard and device-buffer load/store."
        ),
    }
    for sym in standalone_symbols:
        if sym not in functions or not functions[sym]:
            raise AssertionError(f"Symbol {sym} missing from ARM64 disassembly.")
        mnems = functions[sym]
        branches = [
            m for m in mnems if m in ARM64_BRANCH_MNEMONICS or m.startswith("b.")
        ]
        loads = [
            m for m in mnems if any(m.startswith(pfx) for pfx in ARM64_LOAD_OR_LUT_PREFIXES)
        ]
        if mnems[-1] != "ret":
            raise AssertionError(f"Expected {sym} to end with `ret`, got {mnems[-1]!r}")
        if branches:
            report["zero_branches"] = False
            raise AssertionError(f"Forbidden branch instructions in {sym}: {branches}")
        if loads:
            report["zero_lut_loads"] = False
            raise AssertionError(f"Forbidden LUT/memory load instructions in {sym}: {loads}")
        report["symbols"][sym] = {
            "instruction_count": len(mnems),
            "branch_count": 0,
            "memory_load_or_lut_count": 0,
            "mnemonics": mnems,
        }

    lut_only_prefixes = ("adr", "tbl", "tbx")
    for bsym in batch_symbols:
        if bsym not in functions or not functions[bsym]:
            raise AssertionError(f"Batch symbol {bsym} missing from ARM64 disassembly.")
        bmnems = functions[bsym]
        lut_ops = [m for m in bmnems if any(m.startswith(pfx) for pfx in lut_only_prefixes)]
        if lut_ops:
            report["zero_lut_loads"] = False
            raise AssertionError(f"Forbidden LUT/table instructions in batch symbol {bsym}: {lut_ops}")
        report["batch_lut_audit"][bsym] = {
            "instruction_count": len(bmnems),
            "lut_table_op_count": 0,
        }
    return report


def _dispatch_metal_batch(
    art: CompiledSiliconArtifacts,
    kernel_name: str,
    packed_arr: Any,
    scales_arr: Any,
    count: int,
    xor_mask_mut: int = 0,
    bench_reps: int = 0,
) -> Tuple[Any, float, float]:
    out_arr = (ctypes.c_uint64 * count)()
    gpu_sec = ctypes.c_double(0.0)
    wall_sec = ctypes.c_double(0.0)
    err_buf = ctypes.create_string_buffer(512)
    rc = art.metal_lib.mxfp4_metal_dispatch_unpack(
        str(art.metallib_path).encode("utf-8"),
        kernel_name.encode("utf-8"),
        packed_arr,
        scales_arr,
        out_arr,
        ctypes.c_uint32(count),
        ctypes.c_uint64(xor_mask_mut),
        ctypes.c_uint32(bench_reps),
        ctypes.byref(gpu_sec),
        ctypes.byref(wall_sec),
        err_buf,
        512,
    )
    if rc != 0:
        raise RuntimeError(
            f"Metal kernel {kernel_name} failed (rc={rc}): {err_buf.value.decode('utf-8', 'replace')}"
        )
    return out_arr, float(gpu_sec.value), float(wall_sec.value)


def build_exhaustive_and_packed_test_vectors() -> Dict[str, Tuple[List[int], List[int]]]:
    """Construct 100% scalar `(nibble, scale)` sweeps + `131,072` packed 4-lane blocks per format."""
    # 1. All 4,096 scalar states placed across all 4 lanes simultaneously (nib * 0x1111)
    scalar_packed: List[int] = []
    scalar_scales: List[int] = []
    for sc in range(256):
        for nib in range(16):
            scalar_packed.append(nib * 0x1111)
            scalar_scales.append(sc)

    # 2. 131,072 packed 4-lane blocks for MXFP4:
    #    - First 65,536 cover 100% of packed4 in [0x0000 .. 0xFFFF] across all critical scale regimes
    #    - Next 65,536 pair mixed negative/subnormal/zero/max lanes with subnormal RNE & NaN boundaries
    mxfp4_critical_scales = (
        0, 1, 99, 100, 101, 102, 103, 104, 105, 108, 112, 113, 114, 115, 126, 127, 128, 140, 142, 143, 144, 145, 200, 254, 255
    )
    nvfp4_critical_scales = (
        0x00, 0x01, 0x02, 0x03, 0x07, 0x08, 0x38, 0x3B, 0x70, 0x78, 0x7E, 0x7F,
        0x80, 0x81, 0x87, 0x88, 0xB8, 0xBB, 0xF8, 0xFE, 0xFF,
    )

    mxfp4_packed: List[int] = []
    mxfp4_scales: List[int] = []
    nvfp4_packed: List[int] = []
    nvfp4_scales: List[int] = []

    n_mx = len(mxfp4_critical_scales)
    n_nv = len(nvfp4_critical_scales)
    for p in range(65536):
        mxfp4_packed.append(p)
        mxfp4_scales.append(mxfp4_critical_scales[(p * 7 + (p >> 8)) % n_mx])
        nvfp4_packed.append(p)
        nvfp4_scales.append(nvfp4_critical_scales[(p * 11 + (p >> 8)) % n_nv])

    for p in range(65536):
        # Permutedpacked4 ensuring every nibble interacts with adjacent negative/subnormal/zero lanes
        perm = ((p * 0x6C07) ^ (p >> 5) ^ 0x9001) & 0xFFFF
        mxfp4_packed.append(perm)
        mxfp4_scales.append((p * 251) & 0xFF)
        nvfp4_packed.append(perm)
        nvfp4_scales.append((p * 241) & 0xFF)

    return {
        "scalar_4096": (scalar_packed, scalar_scales),
        "mxfp4_packed_131k": (mxfp4_packed, mxfp4_scales),
        "nvfp4_packed_131k": (nvfp4_packed, nvfp4_scales),
    }


def verify_silicon_parity_and_benchmarks(
    art: Optional[CompiledSiliconArtifacts] = None,
    bench_blocks: int = 1 << 20,
    bench_reps: int = 32,
) -> Dict[str, Any]:
    """Run exhaustive scalar + packed 4-lane parity checks and throughput benchmarks on ARM64 + M5 Pro GPU."""
    if bench_blocks < 1 or bench_reps < 1:
        raise ValueError(f"bench_blocks ({bench_blocks}) and bench_reps ({bench_reps}) must be >= 1.")
    own_art = art is None
    silicon = compile_silicon_artifacts() if art is None else art
    try:
        # Step 0: Verify Python rational Fraction RNE oracle matches Lean-mirrored bit-parallel Python SWAR
        py_mismatches = 0
        for sc in range(256):
            for nib in range(16):
                p4 = nib | (((nib + 1) & 0xF) << 4) | (((nib + 5) & 0xF) << 8) | (((nib + 9) & 0xF) << 12)
                if mxfp4_swar_unpack4_py(p4, sc) != mxfp4_ref_unpack4_u64(p4, sc):
                    py_mismatches += 1
        if py_mismatches != 0:
            raise AssertionError(f"Python rational RNE vs SWAR mirror mismatch count: {py_mismatches}")

        disasm = audit_arm64_disassembly(silicon.c_dylib_path)
        vectors = build_exhaustive_and_packed_test_vectors()

        # --- 1. Exhaustive 4,096 MXFP4 + 4,096 NVFP4 Scalar States (all 4 lanes tested) ---
        sc_packed, sc_scales = vectors["scalar_4096"]
        n_sc = len(sc_packed)
        c_sc_packed = (ctypes.c_uint16 * n_sc)(*sc_packed)
        c_sc_scales = (ctypes.c_uint8 * n_sc)(*sc_scales)

        c_mx_sc_out = (ctypes.c_uint64 * n_sc)()
        c_nv_sc_out = (ctypes.c_uint64 * n_sc)()
        silicon.c_lib.mxfp4_swar_unpack_batch(c_sc_packed, c_sc_scales, c_mx_sc_out, n_sc, 0)
        silicon.c_lib.nvfp4_swar_unpack_batch(c_sc_packed, c_sc_scales, c_nv_sc_out, n_sc)

        gpu_mx_sc_out, _, _ = _dispatch_metal_batch(
            silicon, "mxfp4_swar_kernel", c_sc_packed, c_sc_scales, n_sc
        )
        gpu_nv_sc_out, _, _ = _dispatch_metal_batch(
            silicon, "nvfp4_swar_kernel", c_sc_packed, c_sc_scales, n_sc
        )

        mx_scalar_mismatches_direct = 0
        nv_scalar_mismatches_direct = 0
        mx_scalar_mismatches_cpu = 0
        mx_scalar_mismatches_gpu = 0
        nv_scalar_mismatches_cpu = 0
        nv_scalar_mismatches_gpu = 0
        for idx in range(n_sc):
            pk_val = sc_packed[idx]
            sc = sc_scales[idx]
            nib = pk_val & 0xF
            exp_mx_lane = MXFP4_SCALAR_ORACLE[sc][nib]
            exp_mx_u64 = swar_bcast16_py(exp_mx_lane)
            if int(silicon.c_lib.mxfp4_swar_unpack4_u64(pk_val, sc)) != exp_mx_u64:
                mx_scalar_mismatches_direct += 1
            if int(c_mx_sc_out[idx]) != exp_mx_u64:
                mx_scalar_mismatches_cpu += 1
            if int(gpu_mx_sc_out[idx]) != exp_mx_u64:
                mx_scalar_mismatches_gpu += 1

            exp_nv_lane = NVFP4_SCALAR_ORACLE[sc][nib]
            exp_nv_u64 = swar_bcast16_py(exp_nv_lane)
            if int(silicon.c_lib.nvfp4_swar_unpack4_u64(pk_val, sc)) != exp_nv_u64:
                nv_scalar_mismatches_direct += 1
            if int(c_nv_sc_out[idx]) != exp_nv_u64:
                nv_scalar_mismatches_cpu += 1
            if int(gpu_nv_sc_out[idx]) != exp_nv_u64:
                nv_scalar_mismatches_gpu += 1

        # --- 2. 131,072 Packed 4-Lane uint64_t Blocks per Format (262,144 Blocks = 1,048,576 Lanes) ---
        mx_pk, mx_sc = vectors["mxfp4_packed_131k"]
        nv_pk, nv_sc = vectors["nvfp4_packed_131k"]
        n_pk = len(mx_pk)

        c_mx_pk = (ctypes.c_uint16 * n_pk)(*mx_pk)
        c_mx_sc = (ctypes.c_uint8 * n_pk)(*mx_sc)
        c_mx_pk_out = (ctypes.c_uint64 * n_pk)()
        silicon.c_lib.mxfp4_swar_unpack_batch(c_mx_pk, c_mx_sc, c_mx_pk_out, n_pk, 0)
        gpu_mx_pk_out, _, _ = _dispatch_metal_batch(
            silicon, "mxfp4_swar_kernel", c_mx_pk, c_mx_sc, n_pk
        )

        c_nv_pk = (ctypes.c_uint16 * n_pk)(*nv_pk)
        c_nv_sc = (ctypes.c_uint8 * n_pk)(*nv_sc)
        c_nv_pk_out = (ctypes.c_uint64 * n_pk)()
        silicon.c_lib.nvfp4_swar_unpack_batch(c_nv_pk, c_nv_sc, c_nv_pk_out, n_pk)
        gpu_nv_pk_out, _, _ = _dispatch_metal_batch(
            silicon, "nvfp4_swar_kernel", c_nv_pk, c_nv_sc, n_pk
        )

        mx_packed_mismatches_cpu = 0
        mx_packed_mismatches_gpu = 0
        nv_packed_mismatches_cpu = 0
        nv_packed_mismatches_gpu = 0
        for i in range(n_pk):
            ref_mx = mxfp4_ref_unpack4_u64(mx_pk[i], mx_sc[i])
            if int(c_mx_pk_out[i]) != ref_mx:
                mx_packed_mismatches_cpu += 1
            if int(gpu_mx_pk_out[i]) != ref_mx:
                mx_packed_mismatches_gpu += 1

            ref_nv = nvfp4_ref_unpack4_u64(nv_pk[i], nv_sc[i])
            if int(c_nv_pk_out[i]) != ref_nv:
                nv_packed_mismatches_cpu += 1
            if int(gpu_nv_pk_out[i]) != ref_nv:
                nv_packed_mismatches_gpu += 1

        total_mismatches = (
            mx_scalar_mismatches_direct
            + nv_scalar_mismatches_direct
            + mx_scalar_mismatches_cpu
            + mx_scalar_mismatches_gpu
            + nv_scalar_mismatches_cpu
            + nv_scalar_mismatches_gpu
            + mx_packed_mismatches_cpu
            + mx_packed_mismatches_gpu
            + nv_packed_mismatches_cpu
            + nv_packed_mismatches_gpu
        )
        if total_mismatches != 0:
            raise AssertionError(f"Non-zero silicon bit mismatches detected: {total_mismatches}")

        # --- 3. 1-Bit SWAR Mask Mutation Detection on Live CPU & M5 Pro GPU ---
        mut_mask = 1  # flip bit 0 of nz_mask in lane 0
        c_mut_out = (ctypes.c_uint64 * n_sc)()
        silicon.c_lib.mxfp4_swar_unpack_batch(c_sc_packed, c_sc_scales, c_mut_out, n_sc, mut_mask)
        gpu_mut_out, _, _ = _dispatch_metal_batch(
            silicon, "mxfp4_swar_kernel", c_sc_packed, c_sc_scales, n_sc, xor_mask_mut=mut_mask
        )
        cpu_mut_caught = sum(
            1 for i in range(n_sc) if int(c_mut_out[i]) != int(c_mx_sc_out[i])
        )
        gpu_mut_caught = sum(
            1 for i in range(n_sc) if int(gpu_mut_out[i]) != int(gpu_mx_sc_out[i])
        )
        if cpu_mut_caught == 0 or gpu_mut_caught == 0:
            raise AssertionError("1-bit SWAR mask mutation was NOT caught by CPU/GPU parity sweep!")

        # --- 4. Sustained Throughput Benchmark (ARM64 SWAR vs Live Apple M5 Pro GPU) ---
        b_packed = (ctypes.c_uint16 * bench_blocks)()
        b_scales = (ctypes.c_uint8 * bench_blocks)()
        for i in range(bench_blocks):
            b_packed[i] = mx_pk[i % n_pk]
            b_scales[i] = mx_sc[i % n_pk]
        b_out_cpu = (ctypes.c_uint64 * bench_blocks)()
        # Warmup CPU
        silicon.c_lib.mxfp4_swar_bench_seconds(b_packed, b_scales, b_out_cpu, bench_blocks, 2)
        cpu_reps = max(4, bench_reps // 2)
        cpu_sec = float(
            silicon.c_lib.mxfp4_swar_bench_seconds(b_packed, b_scales, b_out_cpu, bench_blocks, cpu_reps)
        )
        cpu_total_weights = float(bench_blocks) * 4.0 * float(cpu_reps)
        # Each 4-lane block reads 2B packed4 + 1B scale + writes 8B Binary16 = 11 bytes traffic
        cpu_total_bytes = float(bench_blocks) * 11.0 * float(cpu_reps)

        _, gpu_hw_sec, gpu_wall_sec = _dispatch_metal_batch(
            silicon,
            "mxfp4_swar_kernel",
            b_packed,
            b_scales,
            bench_blocks,
            xor_mask_mut=0,
            bench_reps=bench_reps,
        )
        gpu_total_weights = float(bench_blocks) * 4.0 * float(bench_reps)
        gpu_total_bytes = float(bench_blocks) * 11.0 * float(bench_reps)
        eff_gpu_sec = gpu_hw_sec if gpu_hw_sec > 1e-6 else gpu_wall_sec

        return {
            "gpu_device_name": silicon.gpu_device_name,
            "arm64_disassembly": disasm,
            "scalar_sweeps": {
                "mxfp4_states_tested": n_sc,
                "nvfp4_states_tested": n_sc,
                "mxfp4_direct_symbol_mismatches": mx_scalar_mismatches_direct,
                "nvfp4_direct_symbol_mismatches": nv_scalar_mismatches_direct,
                "mxfp4_cpu_mismatches": mx_scalar_mismatches_cpu,
                "mxfp4_gpu_mismatches": mx_scalar_mismatches_gpu,
                "nvfp4_cpu_mismatches": nv_scalar_mismatches_cpu,
                "nvfp4_gpu_mismatches": nv_scalar_mismatches_gpu,
            },
            "packed4_sweeps": {
                "mxfp4_blocks_tested": n_pk,
                "nvfp4_blocks_tested": n_pk,
                "total_packed_blocks_tested": 2 * n_pk,
                "total_fp16_lanes_tested": 8 * n_pk,
                "mxfp4_cpu_mismatches": mx_packed_mismatches_cpu,
                "mxfp4_gpu_mismatches": mx_packed_mismatches_gpu,
                "nvfp4_cpu_mismatches": nv_packed_mismatches_cpu,
                "nvfp4_gpu_mismatches": nv_packed_mismatches_gpu,
            },
            "mutation_gate_1bit": {
                "xor_mask": mut_mask,
                "cpu_divergent_states": cpu_mut_caught,
                "gpu_divergent_states": gpu_mut_caught,
            },
            "throughput_benchmark": {
                "blocks_per_pass": bench_blocks,
                "weights_per_pass": bench_blocks * 4,
                "io_accounting": "cached_shared_buffer_logical_11B_per_block_repeated_encoders",
                "cold_dram_bandwidth": False,
                "arm64_swar_single_core": {
                    "reps": cpu_reps,
                    "elapsed_sec": round(cpu_sec, 6),
                    "gweights_per_sec": round(cpu_total_weights / max(cpu_sec, 1e-9) / 1e9, 3),
                    "logical_cached_gb_per_sec": round(cpu_total_bytes / max(cpu_sec, 1e-9) / 1e9, 3),
                    "gb_per_sec": round(cpu_total_bytes / max(cpu_sec, 1e-9) / 1e9, 3),
                },
                "apple_metal_gpu": {
                    "reps": bench_reps,
                    "gpu_kernel_sec": round(gpu_hw_sec, 6),
                    "host_wall_sec": round(gpu_wall_sec, 6),
                    "gweights_per_sec": round(gpu_total_weights / max(eff_gpu_sec, 1e-9) / 1e9, 3),
                    "logical_cached_gb_per_sec": round(gpu_total_bytes / max(eff_gpu_sec, 1e-9) / 1e9, 3),
                    "gb_per_sec": round(gpu_total_bytes / max(eff_gpu_sec, 1e-9) / 1e9, 3),
                },
            },
        }
    finally:
        if own_art:
            silicon.cleanup()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run ARM64 SWAR + Apple Metal GPU MXFP4/NVFP4 verification.")
    parser.add_argument("--bench-blocks", type=int, default=1 << 20)
    parser.add_argument("--bench-reps", type=int, default=32)
    args = parser.parse_args(argv)
    res = verify_silicon_parity_and_benchmarks(
        bench_blocks=args.bench_blocks, bench_reps=args.bench_reps
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
