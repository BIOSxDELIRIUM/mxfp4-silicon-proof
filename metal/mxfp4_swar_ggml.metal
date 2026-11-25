// SPDX-License-Identifier: MIT
// Fused zero-LUT, zero-branch SWAR MXFP4/NVFP4 matrix-vector (`mul_mv`) Metal kernels for Apple Silicon.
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
    const ulong rep16 = 0x0001000100010001UL;
    return ((lanes + swar_bcast16(512UL - threshold)) >> 9) & rep16;
}

inline ulong swar_spread4(ushort packed4) {
    const ulong m_byte = (ulong(0x00FFUL) << 32) | 0x00FFUL;
    const ulong m_nib = 0x000F000F000F000FUL;
    ulong x0 = ulong(packed4);
    ulong x1 = (x0 | (x0 << 24)) & m_byte;
    return (x1 | (x1 << 12)) & m_nib;
}

inline ulong swar_decode_mag2x(ulong x) {
    const ulong rep16 = 0x0001000100010001UL;
    ulong b0 = x & rep16;
    ulong b1 = (x >> 1) & rep16;
    ulong b2 = (x >> 2) & rep16;
    ulong low2 = x & 0x0003000300030003UL;
    ulong m2 = swar_mask16(b2);
    ulong m21 = swar_mask16(b2 & b1);
    ulong hi_base = (b0 | 0x0002000200020002UL) << 1;
    ulong v = (low2 & ~m2) | (hi_base & m2);
    return (v & ~m21) | ((v << 1) & m21);
}

inline ushort ggml_split_half_low4(uint q32) {
    uint v = q32 & 0x0F0F0F0FU;
    uint c = (v | (v >> 4)) & 0x00FF00FFU;
    return ushort((c & 0x000000FFU) | ((c >> 8) & 0x0000FF00U));
}

inline ushort ggml_split_half_high4(uint q32) {
    uint v = (q32 >> 4) & 0x0F0F0F0FU;
    uint c = (v | (v >> 4)) & 0x00FF00FFU;
    return ushort((c & 0x000000FFU) | ((c >> 8) & 0x0000FF00U));
}

inline ulong mxfp4_swar_unpack4(ushort packed4, uchar scale) {
    const ulong rep16 = 0x0001000100010001UL;
    ulong x = swar_spread4(packed4);
    ulong mag2x = swar_decode_mag2x(x);
    ulong u64 = ulong(scale);

    ulong signs = (x & 0x0008000800080008UL) << 12;
    ulong mag = x & 0x0007000700070007UL;
    ulong nz_bit = ((mag + 0x0007000700070007UL) >> 3) & rep16;
    ulong nz_mask = swar_mask16(nz_bit);

    ulong e = (x >> 1) & 0x0003000300030003UL;
    ulong e_nz = ((e + 0x0003000300030003UL) >> 2) & rep16;
    ulong f = x & e_nz;

    ulong p = e + swar_bcast16(u64);
    ulong is_norm_or_ovf = swar_mask16(swar_ge9(p, 114UL));
    ulong is_ovf = swar_mask16(swar_ge9(p, 144UL));

    ulong norm_exp = ((p + 0x018F018F018F018FUL) & 0x001F001F001F001FUL) << 10;
    ulong norm_lanes = norm_exp | (f << 9);

    ulong in_sub_l = (((u64 + 408UL) >> 9) & 1UL) & (((625UL - u64) >> 9) & 1UL);
    ulong mask_sub_l = 0UL - in_sub_l;
    ulong shl = (u64 - 104UL) & 15UL;
    ulong sub_l = (mag2x << shl) & mask_sub_l;

    ulong in_sub_r = (((u64 + 412UL) >> 9) & 1UL) & (((615UL - u64) >> 9) & 1UL);
    ulong mask_sub_r = 0UL - in_sub_r;
    ulong shr = ((103UL - u64) & 3UL) + 1UL;
    ulong q = (mag2x >> shr) & 0x000F000F000F000FUL;
    ulong rem_mask = swar_bcast16((1UL << shr) - 1UL);
    ulong half_val = 1UL << (shr - 1UL);
    ulong rem = mag2x & rem_mask;
    ulong tie_adj = rem + (q & rep16);
    ulong round_up = ((tie_adj + swar_bcast16(15UL - half_val)) >> 4) & rep16;
    ulong sub_r = (q + round_up) & mask_sub_r;
    ulong sub_lanes = sub_l | sub_r;

    ulong finite_mag = (sub_lanes & ~is_norm_or_ovf) | (norm_lanes & is_norm_or_ovf);
    ulong mag_or_inf = (finite_mag & ~is_ovf) | (0x7C007C007C007C00UL & is_ovf);
    ulong finite_or_inf = signs | (mag_or_inf & nz_mask);

    ulong is_nan = (u64 + 1UL) >> 8;
    ulong nan_mask = 0UL - is_nan;
    return (finite_or_inf & ~nan_mask) | (0x7E007E007E007E00UL & nan_mask);
}

// Fused register-only MXFP4 matrix-vector product (split-half ggml block: 32 weights per block = 1B scale + 16B qs).
// One threadgroup per output row; threads stride across blocks and reduce in simdgroup + threadgroup memory.
kernel void mul_mv_mxfp4_f32_swar(
    device const uchar *qs_all [[buffer(0)]],      // [nrows * nblocks * 16]
    device const uchar *scales_all [[buffer(1)]],  // [nrows * nblocks]
    device const half4 *x_vec [[buffer(2)]],       // [nblocks * 8] (32 halfs = 8 x half4 per block)
    device float *y_out [[buffer(3)]],             // [nrows]
    constant uint &nblocks [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    float acc = 0.0f;
    uint row_blk_off = row * nblocks;
    for (uint b = tid; b < nblocks; b += tg_size) {
        uchar sc = scales_all[row_blk_off + b];
        device const uint *q_ptr = (device const uint *)(qs_all + (row_blk_off + b) * 16);
        uint x_base = b * 8;
        #pragma unroll
        for (uint g = 0; g < 4; ++g) {
            uint q32 = q_ptr[g];
            half4 w_lo = as_type<half4>(mxfp4_swar_unpack4(ggml_split_half_low4(q32), sc));
            half4 w_hi = as_type<half4>(mxfp4_swar_unpack4(ggml_split_half_high4(q32), sc));
            acc += dot(float4(w_lo), float4(x_vec[x_base + g]));
            acc += dot(float4(w_hi), float4(x_vec[x_base + 4 + g]));
        }
    }
    acc = simd_sum(acc);
    threadgroup float tg_sums[32];
    if (simd_lane == 0) tg_sums[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint n_simd = (tg_size + 31) / 32;
        for (uint s = 0; s < n_simd; ++s) tot += tg_sums[s];
        y_out[row] = tot;
    }
}

// LUT-based baseline Metal kernel (constant table gather + scalar E8M0 shift) for apples-to-apples cold-DRAM comparison.
constant half k_e2m1_lut[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
   -0.0h,-0.5h,-1.0h,-1.5h,-2.0h,-3.0h,-4.0h,-6.0h
};

inline float e8m0_to_f32_ref(uchar d) {
    if (d == 0xFF) return NAN;
    if (d == 0) return ldexp(1.0f, -127);
    return as_type<float>(uint(d) << 23);
}

kernel void mul_mv_mxfp4_f32_lut(
    device const uchar *qs_all [[buffer(0)]],
    device const uchar *scales_all [[buffer(1)]],
    device const half4 *x_vec [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant uint &nblocks [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    float acc = 0.0f;
    uint row_blk_off = row * nblocks;
    for (uint b = tid; b < nblocks; b += tg_size) {
        float d = e8m0_to_f32_ref(scales_all[row_blk_off + b]);
        device const uchar *qs = qs_all + (row_blk_off + b) * 16;
        uint x_base = b * 8;
        for (uint g = 0; g < 4; ++g) {
            uint base_i = g * 4;
            uchar q0 = qs[base_i], q1 = qs[base_i + 1], q2 = qs[base_i + 2], q3 = qs[base_i + 3];
            float4 w_lo = float4(float(k_e2m1_lut[q0 & 0xF]), float(k_e2m1_lut[q1 & 0xF]),
                                 float(k_e2m1_lut[q2 & 0xF]), float(k_e2m1_lut[q3 & 0xF])) * d;
            float4 w_hi = float4(float(k_e2m1_lut[q0 >> 4]), float(k_e2m1_lut[q1 >> 4]),
                                 float(k_e2m1_lut[q2 >> 4]), float(k_e2m1_lut[q3 >> 4])) * d;
            acc += dot(w_lo, float4(x_vec[x_base + g]));
            acc += dot(w_hi, float4(x_vec[x_base + 4 + g]));
        }
    }
    acc = simd_sum(acc);
    threadgroup float tg_sums[32];
    if (simd_lane == 0) tg_sums[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint n_simd = (tg_size + 31) / 32;
        for (uint s = 0; s < n_simd; ++s) tot += tg_sums[s];
        y_out[row] = tot;
    }
}
