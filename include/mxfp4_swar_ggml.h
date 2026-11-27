/* SPDX-License-Identifier: MIT
 * mxfp4_swar_ggml.h — Header-only zero-LUT, zero-branch 64-bit SWAR dequantizer
 * for OCP MXFP4 (E2M1 x E8M0) and signed FP8-E4M3 NVFP4 (E2M1 x FP8-E4M3) -> IEEE-754 Binary16.
 * Algorithmic BitVec specification verified in Lean 4.33.1 (`Proofs.lean` + `ExtendedProofs.lean`);
 * this header is compiled and tested directly in C99 by `verify_all.py` across `4,096` scalar states
 * per format and `131,072` mixed-lane packed4 blocks (`metal/mxfp4_swar_ggml.metal` hosts standalone MXFP4 Metal kernels;
 * GPU sweeps in `verify_all.py` compile the embedded kernels in `mxfp4_swar_metal.py`).
 */
#ifndef MXFP4_SWAR_GGML_H
#define MXFP4_SWAR_GGML_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint64_t mxfp4_swar_bcast16(uint64_t v) {
    uint64_t v2 = v | (v << 16);
    return v2 | (v2 << 32);
}

static inline uint64_t mxfp4_swar_mask16(uint64_t bit_per_lane) {
    uint64_t hi = bit_per_lane << 15;
    return (hi - bit_per_lane) | hi;
}

static inline uint64_t mxfp4_swar_ge9(uint64_t lanes, uint64_t threshold) {
    const uint64_t rep16 = 0x0001000100010001ULL;
    return ((lanes + mxfp4_swar_bcast16(512ULL - threshold)) >> 9) & rep16;
}

static inline uint64_t mxfp4_swar_spread4(uint16_t packed4) {
    const uint64_t m_byte = 0x00FF000000FFULL;
    const uint64_t m_nib = 0x000F000F000F000FULL;
    uint64_t x0 = (uint64_t)packed4;
    uint64_t x1 = (x0 | (x0 << 24)) & m_byte;
    return (x1 | (x1 << 12)) & m_nib;
}

static inline uint64_t mxfp4_swar_decode_mag2x(uint64_t x) {
    const uint64_t rep16 = 0x0001000100010001ULL;
    uint64_t b0 = x & rep16;
    uint64_t b1 = (x >> 1) & rep16;
    uint64_t b2 = (x >> 2) & rep16;
    uint64_t low2 = x & 0x0003000300030003ULL;
    uint64_t m2 = mxfp4_swar_mask16(b2);
    uint64_t m21 = mxfp4_swar_mask16(b2 & b1);
    uint64_t hi_base = (b0 | 0x0002000200020002ULL) << 1;
    uint64_t v = (low2 & ~m2) | (hi_base & m2);
    return (v & ~m21) | ((v << 1) & m21);
}

static inline uint16_t ggml_split_half_low4_swar(uint32_t q32) {
    uint32_t v = q32 & 0x0F0F0F0FU;
    uint32_t c = (v | (v >> 4)) & 0x00FF00FFU;
    return (uint16_t)((c & 0x000000FFU) | ((c >> 8) & 0x0000FF00U));
}

static inline uint16_t ggml_split_half_high4_swar(uint32_t q32) {
    uint32_t v = (q32 >> 4) & 0x0F0F0F0FU;
    uint32_t c = (v | (v >> 4)) & 0x00FF00FFU;
    return (uint16_t)((c & 0x000000FFU) | ((c >> 8) & 0x0000FF00U));
}

static inline uint64_t mxfp4_swar_unpack4(uint16_t packed4, uint8_t scale) {
    const uint64_t rep16 = 0x0001000100010001ULL;
    uint64_t x = mxfp4_swar_spread4(packed4);
    uint64_t mag2x = mxfp4_swar_decode_mag2x(x);
    uint64_t u64 = (uint64_t)scale;

    uint64_t signs = (x & 0x0008000800080008ULL) << 12;
    uint64_t mag = x & 0x0007000700070007ULL;
    uint64_t nz_bit = ((mag + 0x0007000700070007ULL) >> 3) & rep16;
    uint64_t nz_mask = mxfp4_swar_mask16(nz_bit);

    uint64_t e = (x >> 1) & 0x0003000300030003ULL;
    uint64_t e_nz = ((e + 0x0003000300030003ULL) >> 2) & rep16;
    uint64_t f = x & e_nz;

    uint64_t p = e + mxfp4_swar_bcast16(u64);
    uint64_t is_norm_or_ovf = mxfp4_swar_mask16(mxfp4_swar_ge9(p, 114ULL));
    uint64_t is_ovf = mxfp4_swar_mask16(mxfp4_swar_ge9(p, 144ULL));

    uint64_t norm_exp = ((p + 0x018F018F018F018FULL) & 0x001F001F001F001FULL) << 10;
    uint64_t norm_lanes = norm_exp | (f << 9);

    uint64_t in_sub_l = (((u64 + 408ULL) >> 9) & 1ULL) & (((625ULL - u64) >> 9) & 1ULL);
    uint64_t mask_sub_l = 0ULL - in_sub_l;
    uint64_t shl = (u64 - 104ULL) & 15ULL;
    uint64_t sub_l = (mag2x << shl) & mask_sub_l;

    uint64_t in_sub_r = (((u64 + 412ULL) >> 9) & 1ULL) & (((615ULL - u64) >> 9) & 1ULL);
    uint64_t mask_sub_r = 0ULL - in_sub_r;
    uint64_t shr = ((103ULL - u64) & 3ULL) + 1ULL;
    uint64_t q = (mag2x >> shr) & 0x000F000F000F000FULL;
    uint64_t rem_mask = mxfp4_swar_bcast16((1ULL << shr) - 1ULL);
    uint64_t half_val = 1ULL << (shr - 1ULL);
    uint64_t rem = mag2x & rem_mask;
    uint64_t tie_adj = rem + (q & rep16);
    uint64_t round_up = ((tie_adj + mxfp4_swar_bcast16(15ULL - half_val)) >> 4) & rep16;
    uint64_t sub_r = (q + round_up) & mask_sub_r;
    uint64_t sub_lanes = sub_l | sub_r;

    uint64_t finite_mag = (sub_lanes & ~is_norm_or_ovf) | (norm_lanes & is_norm_or_ovf);
    uint64_t mag_or_inf = (finite_mag & ~is_ovf) | (0x7C007C007C007C00ULL & is_ovf);
    uint64_t finite_or_inf = signs | (mag_or_inf & nz_mask);

    uint64_t is_nan = (u64 + 1ULL) >> 8;
    uint64_t nan_mask = 0ULL - is_nan;
    return (finite_or_inf & ~nan_mask) | (0x7E007E007E007E00ULL & nan_mask);
}

static inline uint64_t nvfp4_swar_unpack4(uint16_t packed4, uint8_t scale) {
    const uint64_t rep16 = 0x0001000100010001ULL;
    uint64_t x = mxfp4_swar_spread4(packed4);
    uint64_t mag2x = mxfp4_swar_decode_mag2x(x);
    uint64_t u64 = (uint64_t)scale;

    uint64_t s_sc_bit = (u64 >> 7) & 1ULL;
    uint64_t signs_elem = (x & 0x0008000800080008ULL) << 12;
    uint64_t signs_scale = mxfp4_swar_bcast16(s_sc_bit << 15);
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

    uint64_t ge16 = mxfp4_swar_ge9(prod, 16ULL);
    uint64_t m_ge16 = mxfp4_swar_mask16(ge16);
    uint64_t p1 = (prod & m_ge16) | ((prod << 4) & ~m_ge16);
    uint64_t msb1 = ge16 << 2;

    uint64_t ge64 = mxfp4_swar_ge9(p1, 64ULL);
    uint64_t m_ge64 = mxfp4_swar_mask16(ge64);
    uint64_t p2 = (p1 & m_ge64) | ((p1 << 2) & ~m_ge64);
    uint64_t msb2 = msb1 | (ge64 << 1);

    uint64_t ge128 = mxfp4_swar_ge9(p2, 128ULL);
    uint64_t m_ge128 = mxfp4_swar_mask16(ge128);
    uint64_t p3 = (p2 & m_ge128) | ((p2 << 1) & ~m_ge128);
    uint64_t msb = msb2 | ge128;

    uint64_t mant10 = (p3 << 3) & 0x03FF03FF03FF03FFULL;
    uint64_t fp16_exp = (mxfp4_swar_bcast16(e_sc_eff + 4ULL) + msb) << 10;

    uint64_t mag = x & 0x0007000700070007ULL;
    uint64_t elem_nz = ((mag + 0x0007000700070007ULL) >> 3) & rep16;
    uint64_t sc_nz = (abs_sc + 127ULL) >> 7;
    uint64_t active_mask = mxfp4_swar_mask16(elem_nz & mxfp4_swar_bcast16(sc_nz));
    uint64_t finite_lanes = signs_out | ((fp16_exp | mant10) & active_mask);

    uint64_t is_nan = (abs_sc + 1ULL) >> 7;
    uint64_t nan_mask = 0ULL - is_nan;
    return (finite_lanes & ~nan_mask) | (0x7E007E007E007E00ULL & nan_mask);
}

#ifdef __cplusplus
}
#endif

#endif /* MXFP4_SWAR_GGML_H */
