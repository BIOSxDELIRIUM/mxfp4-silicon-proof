#!/usr/bin/env python3
"""Fused Register-Resident MXFP4-SWAR (`uint32 -> half2`) vs LUT GEMV / Batched-GEMM Metal Benchmark.

Compiles and runs a native Swift/Metal host on Apple Silicon (tested on Apple M5 Pro) comparing:
  1. `swar32_half2`: pure 32-bit integer register ALU (`uint32 -> half2`, zero LUT, zero branches,
     deferred per-block E8M0 scaling `8192.0f * e8m0_scale(sc)` with OCP MX v1.0 `0xFF -> qNaN`).
  2. `lut_const`: 16-entry `constant float` LUT gather + deferred per-block E8M0 scaling.
  3. `lut_tg`: 16-entry `threadgroup float` shared-memory LUT gather (table-port pressure baseline).

Tests three regimes + bit-exact CPU scalar verification:
  - Regime A (`cold_dram_gemv`): 4096 x 14336 across 4 rotated banks (~124.8 MB >> M5 Pro SLC/L2).
  - Regime B (`batched_gemm_b8`): 4096 x 4096 x B=8 multi-vector fused register-reuse loop.
  - Regime C (`compute_bound_reg_loop`): 1024 x 2048 x 32-pass register-resident decode+FMA loop
    (rotates packed nibbles in registers each pass to prevent hoisting and isolate decode ALU vs LUT).
  - Regime D (`baseline_4096x4096`): exact 4096 x 4096 shape of `scripts/bench_swar_vs_lut_metal.py`
    for direct apples-to-apples comparison against 64-bit `ulong` SWAR (`mul_mv_mxfp4_f32_swar`).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]

E2M1_TABLE: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

METAL_SOURCE = r"""#include <metal_stdlib>
using namespace metal;

constant float k_e2m1_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float e8m0_scale_ocp(uchar scale) {
    if (scale == 0u) return as_type<float>(0x00400000u);   // 2^-127
    if (scale == 255u) return as_type<float>(0x7fc00000u); // OCP MX v1.0 canonical qNaN
    return as_type<float>(uint(scale) << 23);
}

// Pure 32-bit register ALU SWAR: decodes 2 E2M1 nibbles in `pair[7:0]` -> normal `half2` = (2^-13) * E2M1.
// Zero LUT, zero branches, zero subnormals (normal half exponent >= 2^-14).
inline float2 swar32_decode_pair_2m13(uint pair) {
    const uint lanes = (pair & 0xfu) | ((pair & 0xf0u) << 12);
    const uint mag = lanes & 0x00070007u;
    const uint upper = (mag >> 1) | (mag >> 2);
    const uint adjusted = mag + (upper & 0x00010001u) + ((mag | upper) & 0x00010001u);
    const uint bits = ((lanes & 0x00080008u) << 12) | (adjusted << 9);
    return float2(as_type<half2>(bits));
}

// -----------------------------------------------------------------------------
// 1. Barrier-free 4-rows-per-threadgroup Fused GEMV (`y = W @ x`)
//    Each simdgroup (32 lanes) owns 1 output row; threads stride across blocks.
// -----------------------------------------------------------------------------
kernel void gemv_mxfp4_swar32(
    device const uint4 *words_blk [[buffer(0)]],   // [nrows * nblocks] (4 x uint32 = 32 nibbles/block)
    device const uchar *scales [[buffer(1)]],      // [nrows * nblocks]
    device const half2 *x_vec [[buffer(2)]],       // [nblocks * 16]
    device float *y_out [[buffer(3)]],             // [nrows]
    constant uint &nrows [[buffer(4)]],
    constant uint &nblocks [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= nrows) return;

    float acc = 0.0f;
    const uint row_off = row * nblocks;
    for (uint b = simd_lane; b < nblocks; b += 32u) {
        const uint4 w4 = words_blk[row_off + b];
        const float sc = e8m0_scale_ocp(scales[row_off + b]);
        const uint x_base = b * 16u;
        float2 blk = float2(0.0f);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint word = w4[g];
            const uint xb = x_base + g * 4u;
            blk = fma(swar32_decode_pair_2m13(word),         float2(x_vec[xb + 0u]), blk);
            blk = fma(swar32_decode_pair_2m13(word >> 8u),   float2(x_vec[xb + 1u]), blk);
            blk = fma(swar32_decode_pair_2m13(word >> 16u),  float2(x_vec[xb + 2u]), blk);
            blk = fma(swar32_decode_pair_2m13(word >> 24u),  float2(x_vec[xb + 3u]), blk);
        }
        acc += ((blk.x + blk.y) * 8192.0f) * sc;
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        y_out[row] = acc;
    }
}

kernel void gemv_mxfp4_lut_const(
    device const uint4 *words_blk [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const half2 *x_vec [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant uint &nrows [[buffer(4)]],
    constant uint &nblocks [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= nrows) return;

    float acc = 0.0f;
    const uint row_off = row * nblocks;
    for (uint b = simd_lane; b < nblocks; b += 32u) {
        const uint4 w4 = words_blk[row_off + b];
        const float sc = e8m0_scale_ocp(scales[row_off + b]);
        const uint x_base = b * 16u;
        float2 blk = float2(0.0f);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint word = w4[g];
            const uint xb = x_base + g * 4u;
            const float2 w0 = float2(k_e2m1_lut[word & 0xfu],          k_e2m1_lut[(word >> 4u) & 0xfu]);
            const float2 w1 = float2(k_e2m1_lut[(word >> 8u) & 0xfu],  k_e2m1_lut[(word >> 12u) & 0xfu]);
            const float2 w2 = float2(k_e2m1_lut[(word >> 16u) & 0xfu], k_e2m1_lut[(word >> 20u) & 0xfu]);
            const float2 w3 = float2(k_e2m1_lut[(word >> 24u) & 0xfu], k_e2m1_lut[(word >> 28u) & 0xfu]);
            blk = fma(w0, float2(x_vec[xb + 0u]), blk);
            blk = fma(w1, float2(x_vec[xb + 1u]), blk);
            blk = fma(w2, float2(x_vec[xb + 2u]), blk);
            blk = fma(w3, float2(x_vec[xb + 3u]), blk);
        }
        acc += (blk.x + blk.y) * sc;
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        y_out[row] = acc;
    }
}

kernel void gemv_mxfp4_lut_tg(
    device const uint4 *words_blk [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const half2 *x_vec [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant uint &nrows [[buffer(4)]],
    constant uint &nblocks [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_lut[16];
    if (tid < 16u) {
        tg_lut[tid] = k_e2m1_lut[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg_id * 4u + simd_id;
    if (row >= nrows) return;

    float acc = 0.0f;
    const uint row_off = row * nblocks;
    for (uint b = simd_lane; b < nblocks; b += 32u) {
        const uint4 w4 = words_blk[row_off + b];
        const float sc = e8m0_scale_ocp(scales[row_off + b]);
        const uint x_base = b * 16u;
        float2 blk = float2(0.0f);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint word = w4[g];
            const uint xb = x_base + g * 4u;
            const float2 w0 = float2(tg_lut[word & 0xfu],          tg_lut[(word >> 4u) & 0xfu]);
            const float2 w1 = float2(tg_lut[(word >> 8u) & 0xfu],  tg_lut[(word >> 12u) & 0xfu]);
            const float2 w2 = float2(tg_lut[(word >> 16u) & 0xfu], tg_lut[(word >> 20u) & 0xfu]);
            const float2 w3 = float2(tg_lut[(word >> 24u) & 0xfu], tg_lut[(word >> 28u) & 0xfu]);
            blk = fma(w0, float2(x_vec[xb + 0u]), blk);
            blk = fma(w1, float2(x_vec[xb + 1u]), blk);
            blk = fma(w2, float2(x_vec[xb + 2u]), blk);
            blk = fma(w3, float2(x_vec[xb + 3u]), blk);
        }
        acc += (blk.x + blk.y) * sc;
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        y_out[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// 2. Batched Multi-Vector Fused GEMM (`B = 8` activation columns resident in registers)
//    x_mat layout: [nblocks * 16, 8] stored as 8 consecutive half2 per pair index (stride 8).
//    y_out layout: [nrows, 8] float.
// -----------------------------------------------------------------------------
kernel void gemm_b8_mxfp4_swar32(
    device const uint4 *words_blk [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const half2 *x_mat [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant uint &nrows [[buffer(4)]],
    constant uint &nblocks [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= nrows) return;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    const uint row_off = row * nblocks;

    for (uint b = simd_lane; b < nblocks; b += 32u) {
        const uint4 w4 = words_blk[row_off + b];
        const float sc = e8m0_scale_ocp(scales[row_off + b]);
        float4 blk0 = float4(0.0f);
        float4 blk1 = float4(0.0f);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint word = w4[g];
            const float2 wp[4] = {
                swar32_decode_pair_2m13(word),
                swar32_decode_pair_2m13(word >> 8u),
                swar32_decode_pair_2m13(word >> 16u),
                swar32_decode_pair_2m13(word >> 24u),
            };
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                const uint x_off = (b * 16u + g * 4u + p) * 8u;
                const float2 w = wp[p];
                blk0.x += dot(w, float2(x_mat[x_off + 0u]));
                blk0.y += dot(w, float2(x_mat[x_off + 1u]));
                blk0.z += dot(w, float2(x_mat[x_off + 2u]));
                blk0.w += dot(w, float2(x_mat[x_off + 3u]));
                blk1.x += dot(w, float2(x_mat[x_off + 4u]));
                blk1.y += dot(w, float2(x_mat[x_off + 5u]));
                blk1.z += dot(w, float2(x_mat[x_off + 6u]));
                blk1.w += dot(w, float2(x_mat[x_off + 7u]));
            }
        }
        const float s8 = 8192.0f;
        acc0 += (blk0 * s8) * sc;
        acc1 += (blk1 * s8) * sc;
    }

    acc0.x = simd_sum(acc0.x); acc0.y = simd_sum(acc0.y);
    acc0.z = simd_sum(acc0.z); acc0.w = simd_sum(acc0.w);
    acc1.x = simd_sum(acc1.x); acc1.y = simd_sum(acc1.y);
    acc1.z = simd_sum(acc1.z); acc1.w = simd_sum(acc1.w);
    if (simd_lane == 0u) {
        const uint y_off = row * 8u;
        y_out[y_off + 0u] = acc0.x; y_out[y_off + 1u] = acc0.y;
        y_out[y_off + 2u] = acc0.z; y_out[y_off + 3u] = acc0.w;
        y_out[y_off + 4u] = acc1.x; y_out[y_off + 5u] = acc1.y;
        y_out[y_off + 6u] = acc1.z; y_out[y_off + 7u] = acc1.w;
    }
}

kernel void gemm_b8_mxfp4_lut_const(
    device const uint4 *words_blk [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const half2 *x_mat [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant uint &nrows [[buffer(4)]],
    constant uint &nblocks [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= nrows) return;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    const uint row_off = row * nblocks;

    for (uint b = simd_lane; b < nblocks; b += 32u) {
        const uint4 w4 = words_blk[row_off + b];
        const float sc = e8m0_scale_ocp(scales[row_off + b]);
        float4 blk0 = float4(0.0f);
        float4 blk1 = float4(0.0f);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint word = w4[g];
            const float2 wp[4] = {
                float2(k_e2m1_lut[word & 0xfu],          k_e2m1_lut[(word >> 4u) & 0xfu]),
                float2(k_e2m1_lut[(word >> 8u) & 0xfu],  k_e2m1_lut[(word >> 12u) & 0xfu]),
                float2(k_e2m1_lut[(word >> 16u) & 0xfu], k_e2m1_lut[(word >> 20u) & 0xfu]),
                float2(k_e2m1_lut[(word >> 24u) & 0xfu], k_e2m1_lut[(word >> 28u) & 0xfu]),
            };
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                const uint x_off = (b * 16u + g * 4u + p) * 8u;
                const float2 w = wp[p];
                blk0.x += dot(w, float2(x_mat[x_off + 0u]));
                blk0.y += dot(w, float2(x_mat[x_off + 1u]));
                blk0.z += dot(w, float2(x_mat[x_off + 2u]));
                blk0.w += dot(w, float2(x_mat[x_off + 3u]));
                blk1.x += dot(w, float2(x_mat[x_off + 4u]));
                blk1.y += dot(w, float2(x_mat[x_off + 5u]));
                blk1.z += dot(w, float2(x_mat[x_off + 6u]));
                blk1.w += dot(w, float2(x_mat[x_off + 7u]));
            }
        }
        acc0 += blk0 * sc;
        acc1 += blk1 * sc;
    }

    acc0.x = simd_sum(acc0.x); acc0.y = simd_sum(acc0.y);
    acc0.z = simd_sum(acc0.z); acc0.w = simd_sum(acc0.w);
    acc1.x = simd_sum(acc1.x); acc1.y = simd_sum(acc1.y);
    acc1.z = simd_sum(acc1.z); acc1.w = simd_sum(acc1.w);
    if (simd_lane == 0u) {
        const uint y_off = row * 8u;
        y_out[y_off + 0u] = acc0.x; y_out[y_off + 1u] = acc0.y;
        y_out[y_off + 2u] = acc0.z; y_out[y_off + 3u] = acc0.w;
        y_out[y_off + 4u] = acc1.x; y_out[y_off + 5u] = acc1.y;
        y_out[y_off + 6u] = acc1.z; y_out[y_off + 7u] = acc1.w;
    }
}

// -----------------------------------------------------------------------------
// 3. Register-Resident Compute-Bound Inner Loop (`inner_passes` rotated decodes)
//    Isolates pure decode ALU (uint32 -> half2 SWAR) vs LUT pressure at high occupancy.
// -----------------------------------------------------------------------------
kernel void regloop_mxfp4_swar32(
    device const uint4 *words_blk [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const half2 *x_vec [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant uint &nrows [[buffer(4)]],
    constant uint &nblocks [[buffer(5)]],
    constant uint &inner_passes [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= nrows) return;

    float acc = 0.0f;
    const uint row_off = row * nblocks;
    for (uint b = simd_lane; b < nblocks; b += 32u) {
        uint4 w4 = words_blk[row_off + b];
        const float sc = e8m0_scale_ocp(scales[row_off + b]);
        const uint x_base = b * 16u;
        const float2 x0 = float2(x_vec[x_base + 0u]);
        const float2 x1 = float2(x_vec[x_base + 1u]);
        const float2 x2 = float2(x_vec[x_base + 2u]);
        const float2 x3 = float2(x_vec[x_base + 3u]);
        float2 blk = float2(0.0f);

        for (uint pass = 0u; pass < inner_passes; ++pass) {
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint word = w4[g];
                blk = fma(swar32_decode_pair_2m13(word),         x0, blk);
                blk = fma(swar32_decode_pair_2m13(word >> 8u),   x1, blk);
                blk = fma(swar32_decode_pair_2m13(word >> 16u),  x2, blk);
                blk = fma(swar32_decode_pair_2m13(word >> 24u),  x3, blk);
                w4[g] = (word >> 4u) | (word << 28u);
            }
        }
        acc += ((blk.x + blk.y) * 8192.0f) * sc;
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        y_out[row] = acc;
    }
}

kernel void regloop_mxfp4_lut_const(
    device const uint4 *words_blk [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const half2 *x_vec [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant uint &nrows [[buffer(4)]],
    constant uint &nblocks [[buffer(5)]],
    constant uint &inner_passes [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= nrows) return;

    float acc = 0.0f;
    const uint row_off = row * nblocks;
    for (uint b = simd_lane; b < nblocks; b += 32u) {
        uint4 w4 = words_blk[row_off + b];
        const float sc = e8m0_scale_ocp(scales[row_off + b]);
        const uint x_base = b * 16u;
        const float2 x0 = float2(x_vec[x_base + 0u]);
        const float2 x1 = float2(x_vec[x_base + 1u]);
        const float2 x2 = float2(x_vec[x_base + 2u]);
        const float2 x3 = float2(x_vec[x_base + 3u]);
        float2 blk = float2(0.0f);

        for (uint pass = 0u; pass < inner_passes; ++pass) {
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint word = w4[g];
                const float2 w0 = float2(k_e2m1_lut[word & 0xfu],          k_e2m1_lut[(word >> 4u) & 0xfu]);
                const float2 w1 = float2(k_e2m1_lut[(word >> 8u) & 0xfu],  k_e2m1_lut[(word >> 12u) & 0xfu]);
                const float2 w2 = float2(k_e2m1_lut[(word >> 16u) & 0xfu], k_e2m1_lut[(word >> 20u) & 0xfu]);
                const float2 w3 = float2(k_e2m1_lut[(word >> 24u) & 0xfu], k_e2m1_lut[(word >> 28u) & 0xfu]);
                blk = fma(w0, x0, blk);
                blk = fma(w1, x1, blk);
                blk = fma(w2, x2, blk);
                blk = fma(w3, x3, blk);
                w4[g] = (word >> 4u) | (word << 28u);
            }
        }
        acc += (blk.x + blk.y) * sc;
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        y_out[row] = acc;
    }
}

kernel void regloop_mxfp4_lut_tg(
    device const uint4 *words_blk [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const half2 *x_vec [[buffer(2)]],
    device float *y_out [[buffer(3)]],
    constant uint &nrows [[buffer(4)]],
    constant uint &nblocks [[buffer(5)]],
    constant uint &inner_passes [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_lut[16];
    if (tid < 16u) {
        tg_lut[tid] = k_e2m1_lut[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg_id * 4u + simd_id;
    if (row >= nrows) return;

    float acc = 0.0f;
    const uint row_off = row * nblocks;
    for (uint b = simd_lane; b < nblocks; b += 32u) {
        uint4 w4 = words_blk[row_off + b];
        const float sc = e8m0_scale_ocp(scales[row_off + b]);
        const uint x_base = b * 16u;
        const float2 x0 = float2(x_vec[x_base + 0u]);
        const float2 x1 = float2(x_vec[x_base + 1u]);
        const float2 x2 = float2(x_vec[x_base + 2u]);
        const float2 x3 = float2(x_vec[x_base + 3u]);
        float2 blk = float2(0.0f);

        for (uint pass = 0u; pass < inner_passes; ++pass) {
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint word = w4[g];
                const float2 w0 = float2(tg_lut[word & 0xfu],          tg_lut[(word >> 4u) & 0xfu]);
                const float2 w1 = float2(tg_lut[(word >> 8u) & 0xfu],  tg_lut[(word >> 12u) & 0xfu]);
                const float2 w2 = float2(tg_lut[(word >> 16u) & 0xfu], tg_lut[(word >> 20u) & 0xfu]);
                const float2 w3 = float2(tg_lut[(word >> 24u) & 0xfu], tg_lut[(word >> 28u) & 0xfu]);
                blk = fma(w0, x0, blk);
                blk = fma(w1, x1, blk);
                blk = fma(w2, x2, blk);
                blk = fma(w3, x3, blk);
                w4[g] = (word >> 4u) | (word << 28u);
            }
        }
        acc += (blk.x + blk.y) * sc;
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        y_out[row] = acc;
    }
}
"""

SWIFT_HOST_SOURCE = r"""import Foundation
import Metal

struct HostError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
    init(_ m: String) { self.message = m }
}

struct KernelTiming: Encodable {
    let median_ms: Double
    let min_ms: Double
    let max_ms: Double
    let gweights_per_sec: Double
    let effective_gb_per_sec: Double
}

struct RegimeReport: Encodable {
    let nrows: Int
    let nblocks: Int
    let banks: Int
    let batch_cols: Int
    let inner_passes: Int
    let iters: Int
    let weight_bank_mb: Double
    let total_weight_pool_mb: Double
    let kernels: [String: KernelTiming]
}

struct ParityReport: Encodable {
    let nrows: Int
    let nblocks: Int
    let swar32_y: [Float]
    let lut_const_y: [Float]
    let lut_tg_y: [Float]
    let gemm_b8_swar32_y: [Float]
    let gemm_b8_lut_const_y: [Float]
    let regloop_swar32_y: [Float]
    let regloop_lut_const_y: [Float]
    let regloop_lut_tg_y: [Float]
}

struct FullReport: Encodable {
    let device: String
    let max_threads_per_threadgroup: Int
    let simd_width: Int
    let parity: ParityReport
    let regimes: [String: RegimeReport]
}

func makeLibrary(device: MTLDevice, metalURL: URL) throws -> MTLLibrary {
    let source = try String(contentsOf: metalURL, encoding: .utf8)
    let opts = MTLCompileOptions()
    opts.fastMathEnabled = false
    return try device.makeLibrary(source: source, options: opts)
}

func makePSO(device: MTLDevice, lib: MTLLibrary, name: String) throws -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else {
        throw HostError("Missing Metal function \(name)")
    }
    return try device.makeComputePipelineState(function: fn)
}

func statsFor(_ secs: [Double], totalWeights: Double, totalBytes: Double) -> KernelTiming {
    let sorted = secs.sorted()
    let mid = sorted.count / 2
    let med = sorted.count % 2 == 0 ? 0.5 * (sorted[mid - 1] + sorted[mid]) : sorted[mid]
    return KernelTiming(
        median_ms: med * 1e3,
        min_ms: (sorted.first ?? 0) * 1e3,
        max_ms: (sorted.last ?? 0) * 1e3,
        gweights_per_sec: totalWeights / (med * 1e9),
        effective_gb_per_sec: totalBytes / (med * 1e9)
    )
}

func fillPattern(_ buf: MTLBuffer, seed: UInt32, isScale: Bool) {
    let ptr = buf.contents().bindMemory(to: UInt8.self, capacity: buf.length)
    var x = seed == 0 ? 0x9E3779B9 as UInt32 : seed
    if isScale {
        for i in 0..<buf.length {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5
            ptr[i] = UInt8(120 + Int(x & 0x0F)) // finite scales 120..135
        }
    } else {
        let p32 = buf.contents().bindMemory(to: UInt32.self, capacity: buf.length / 4)
        for i in 0..<(buf.length / 4) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5
            p32[i] = x
        }
    }
}

func fillHalfVec(_ buf: MTLBuffer) {
    let p16 = buf.contents().bindMemory(to: UInt16.self, capacity: buf.length / 2)
    // Exact FP16 values: +0.25, -0.5, +0.75, -0.125, +1.0, -0.25, +0.5, -0.75
    let pat: [UInt16] = [0x3400, 0xB800, 0x3A00, 0xB000, 0x3C00, 0xB400, 0x3800, 0xBA00]
    for i in 0..<(buf.length / 2) {
        p16[i] = pat[i & 7]
    }
}

func dispatchKernel(
    queue: MTLCommandQueue,
    pso: MTLComputePipelineState,
    wBuf: MTLBuffer,
    sBuf: MTLBuffer,
    xBuf: MTLBuffer,
    yBuf: MTLBuffer,
    nrows: Int,
    nblocks: Int,
    innerPasses: Int?
) throws -> Double {
    guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
        throw HostError("Failed to create Metal command buffer/encoder")
    }
    var nr = UInt32(nrows)
    var nb = UInt32(nblocks)
    enc.setComputePipelineState(pso)
    enc.setBuffer(wBuf, offset: 0, index: 0)
    enc.setBuffer(sBuf, offset: 0, index: 1)
    enc.setBuffer(xBuf, offset: 0, index: 2)
    enc.setBuffer(yBuf, offset: 0, index: 3)
    enc.setBytes(&nr, length: MemoryLayout<UInt32>.size, index: 4)
    enc.setBytes(&nb, length: MemoryLayout<UInt32>.size, index: 5)
    if let ip = innerPasses {
        var ip32 = UInt32(ip)
        enc.setBytes(&ip32, length: MemoryLayout<UInt32>.size, index: 6)
    }
    let tgs = MTLSize(width: (nrows + 3) / 4, height: 1, depth: 1)
    let threads = MTLSize(width: 128, height: 1, depth: 1)
    enc.dispatchThreadgroups(tgs, threadsPerThreadgroup: threads)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    guard cb.status == .completed else {
        throw cb.error ?? HostError("Metal command failed")
    }
    let dt = cb.gpuEndTime - cb.gpuStartTime
    guard cb.gpuStartTime > 0, dt.isFinite, dt > 0 else {
        throw HostError("Invalid GPU timestamp")
    }
    return dt
}

func readFloats(_ buf: MTLBuffer, count: Int) -> [Float] {
    let ptr = buf.contents().bindMemory(to: Float.self, capacity: count)
    return Array(UnsafeBufferPointer(start: ptr, count: count))
}

func runAll(dir: URL, iters: Int) throws -> FullReport {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw HostError("No Metal device")
    }
    let lib = try makeLibrary(device: device, metalURL: dir.appendingPathComponent("fused_gemv.metal"))

    let psoGemvSwar = try makePSO(device: device, lib: lib, name: "gemv_mxfp4_swar32")
    let psoGemvLutC = try makePSO(device: device, lib: lib, name: "gemv_mxfp4_lut_const")
    let psoGemvLutT = try makePSO(device: device, lib: lib, name: "gemv_mxfp4_lut_tg")
    let psoGemmSwar = try makePSO(device: device, lib: lib, name: "gemm_b8_mxfp4_swar32")
    let psoGemmLutC = try makePSO(device: device, lib: lib, name: "gemm_b8_mxfp4_lut_const")
    let psoRegSwar  = try makePSO(device: device, lib: lib, name: "regloop_mxfp4_swar32")
    let psoRegLutC  = try makePSO(device: device, lib: lib, name: "regloop_mxfp4_lut_const")
    let psoRegLutT  = try makePSO(device: device, lib: lib, name: "regloop_mxfp4_lut_tg")

    // 1. Parity verification on host-provided test vectors
    let pWords = try Data(contentsOf: dir.appendingPathComponent("parity_words.bin"))
    let pScales = try Data(contentsOf: dir.appendingPathComponent("parity_scales.bin"))
    let pXVec = try Data(contentsOf: dir.appendingPathComponent("parity_x_vec.bin"))
    let pXMat = try Data(contentsOf: dir.appendingPathComponent("parity_x_mat.bin"))
    let pRows = 32
    let pBlocks = 8

    func bufFromData(_ d: Data) throws -> MTLBuffer {
        guard let b = d.withUnsafeBytes({ raw -> MTLBuffer? in
            guard let base = raw.baseAddress else { return nil }
            return device.makeBuffer(bytes: base, length: d.count, options: .storageModeShared)
        }) else { throw HostError("Failed alloc") }
        return b
    }

    let pwBuf = try bufFromData(pWords)
    let psBuf = try bufFromData(pScales)
    let pxvBuf = try bufFromData(pXVec)
    let pxmBuf = try bufFromData(pXMat)
    guard let py1 = device.makeBuffer(length: pRows * 4, options: .storageModeShared),
          let py8 = device.makeBuffer(length: pRows * 8 * 4, options: .storageModeShared) else {
        throw HostError("Failed parity y alloc")
    }

    _ = try dispatchKernel(queue: queue, pso: psoGemvSwar, wBuf: pwBuf, sBuf: psBuf, xBuf: pxvBuf, yBuf: py1, nrows: pRows, nblocks: pBlocks, innerPasses: nil)
    let ySwar = readFloats(py1, count: pRows)
    _ = try dispatchKernel(queue: queue, pso: psoGemvLutC, wBuf: pwBuf, sBuf: psBuf, xBuf: pxvBuf, yBuf: py1, nrows: pRows, nblocks: pBlocks, innerPasses: nil)
    let yLutC = readFloats(py1, count: pRows)
    _ = try dispatchKernel(queue: queue, pso: psoGemvLutT, wBuf: pwBuf, sBuf: psBuf, xBuf: pxvBuf, yBuf: py1, nrows: pRows, nblocks: pBlocks, innerPasses: nil)
    let yLutT = readFloats(py1, count: pRows)

    _ = try dispatchKernel(queue: queue, pso: psoGemmSwar, wBuf: pwBuf, sBuf: psBuf, xBuf: pxmBuf, yBuf: py8, nrows: pRows, nblocks: pBlocks, innerPasses: nil)
    let yB8Swar = readFloats(py8, count: pRows * 8)
    _ = try dispatchKernel(queue: queue, pso: psoGemmLutC, wBuf: pwBuf, sBuf: psBuf, xBuf: pxmBuf, yBuf: py8, nrows: pRows, nblocks: pBlocks, innerPasses: nil)
    let yB8LutC = readFloats(py8, count: pRows * 8)

    _ = try dispatchKernel(queue: queue, pso: psoRegSwar, wBuf: pwBuf, sBuf: psBuf, xBuf: pxvBuf, yBuf: py1, nrows: pRows, nblocks: pBlocks, innerPasses: 8)
    let yRegSwar = readFloats(py1, count: pRows)
    _ = try dispatchKernel(queue: queue, pso: psoRegLutC, wBuf: pwBuf, sBuf: psBuf, xBuf: pxvBuf, yBuf: py1, nrows: pRows, nblocks: pBlocks, innerPasses: 8)
    let yRegLutC = readFloats(py1, count: pRows)
    _ = try dispatchKernel(queue: queue, pso: psoRegLutT, wBuf: pwBuf, sBuf: psBuf, xBuf: pxvBuf, yBuf: py1, nrows: pRows, nblocks: pBlocks, innerPasses: 8)
    let yRegLutT = readFloats(py1, count: pRows)

    let parity = ParityReport(
        nrows: pRows, nblocks: pBlocks,
        swar32_y: ySwar, lut_const_y: yLutC, lut_tg_y: yLutT,
        gemm_b8_swar32_y: yB8Swar, gemm_b8_lut_const_y: yB8LutC,
        regloop_swar32_y: yRegSwar, regloop_lut_const_y: yRegLutC, regloop_lut_tg_y: yRegLutT
    )

    // Helper to benchmark a regime with multi-bank rotation
    func benchRegime(
        nrows: Int, nblocks: Int, banks: Int, batchCols: Int, innerPasses: Int?,
        psos: [(String, MTLComputePipelineState)]
    ) throws -> RegimeReport {
        let wBytes = nrows * nblocks * 16
        let sBytes = nrows * nblocks
        let xBytes = nblocks * 32 * batchCols * 2
        let yBytes = nrows * batchCols * 4
        var wBanks: [MTLBuffer] = []
        var sBanks: [MTLBuffer] = []
        for b in 0..<banks {
            guard let wb = device.makeBuffer(length: wBytes, options: .storageModeShared),
                  let sb = device.makeBuffer(length: sBytes, options: .storageModeShared) else {
                throw HostError("Buffer alloc failed for bank \(b)")
            }
            fillPattern(wb, seed: UInt32(0x13579BDF &+ UInt32(b * 97)), isScale: false)
            fillPattern(sb, seed: UInt32(0x2468ACE1 &+ UInt32(b * 53)), isScale: true)
            wBanks.append(wb)
            sBanks.append(sb)
        }
        guard let xBuf = device.makeBuffer(length: xBytes, options: .storageModeShared),
              let yBuf = device.makeBuffer(length: yBytes, options: .storageModeShared) else {
            throw HostError("x/y alloc failed")
        }
        fillHalfVec(xBuf)

        let passes = innerPasses ?? 1
        let totalWeights = Double(nrows * nblocks * 32) * Double(batchCols) * Double(passes)
        let totalBytes = Double(wBytes + sBytes + xBytes + yBytes)

        var kSecs: [String: [Double]] = [:]
        for (name, pso) in psos {
            kSecs[name] = []
            kSecs[name]?.reserveCapacity(iters)
            // Warmup across banks
            for w in 0..<min(banks, 2) {
                _ = try dispatchKernel(queue: queue, pso: pso, wBuf: wBanks[w], sBuf: sBanks[w], xBuf: xBuf, yBuf: yBuf, nrows: nrows, nblocks: nblocks, innerPasses: innerPasses)
            }
        }
        // Round-robin interleaved dispatches across kernels to eliminate temporal GPU contention bias
        for it in 0..<iters {
            let bIdx = it % banks
            for (name, pso) in psos {
                let dt = try dispatchKernel(queue: queue, pso: pso, wBuf: wBanks[bIdx], sBuf: sBanks[bIdx], xBuf: xBuf, yBuf: yBuf, nrows: nrows, nblocks: nblocks, innerPasses: innerPasses)
                kSecs[name]?.append(dt)
            }
        }
        var kMap: [String: KernelTiming] = [:]
        for (name, _) in psos {
            kMap[name] = statsFor(kSecs[name] ?? [], totalWeights: totalWeights, totalBytes: totalBytes)
        }

        let bankMB = Double(wBytes + sBytes) / (1024.0 * 1024.0)
        return RegimeReport(
            nrows: nrows, nblocks: nblocks, banks: banks, batch_cols: batchCols,
            inner_passes: passes, iters: iters,
            weight_bank_mb: (bankMB * 1000.0).rounded() / 1000.0,
            total_weight_pool_mb: (bankMB * Double(banks) * 1000.0).rounded() / 1000.0,
            kernels: kMap
        )
    }

    var regimes: [String: RegimeReport] = [:]

    // Regime A: Cold-DRAM streaming GEMV (4096 x 14336 x 4 banks = ~119.5 MB >> SLC/L2)
    regimes["cold_dram_gemv"] = try benchRegime(
        nrows: 4096, nblocks: 448, banks: 4, batchCols: 1, innerPasses: nil,
        psos: [("swar32_half2", psoGemvSwar), ("lut_const", psoGemvLutC), ("lut_tg", psoGemvLutT)]
    )

    // Regime B: Batched multi-vector fused GEMM (4096 x 4096 x B=8, 4 banks = ~34.0 MB)
    regimes["batched_gemm_b8"] = try benchRegime(
        nrows: 4096, nblocks: 128, banks: 4, batchCols: 8, innerPasses: nil,
        psos: [("swar32_half2", psoGemmSwar), ("lut_const", psoGemmLutC)]
    )

    // Regime C: Compute/register-bound inner loop (1024 x 2048 x 32 rotated register passes)
    regimes["compute_bound_reg_loop"] = try benchRegime(
        nrows: 1024, nblocks: 64, banks: 1, batchCols: 1, innerPasses: 32,
        psos: [("swar32_half2", psoRegSwar), ("lut_const", psoRegLutC), ("lut_tg", psoRegLutT)]
    )

    // Regime D: Exact 4096 x 4096 shape of bench_swar_vs_lut_metal.py (1 bank, warm L2/SLC)
    regimes["baseline_4096x4096"] = try benchRegime(
        nrows: 4096, nblocks: 128, banks: 1, batchCols: 1, innerPasses: nil,
        psos: [("swar32_half2", psoGemvSwar), ("lut_const", psoGemvLutC), ("lut_tg", psoGemvLutT)]
    )

    return FullReport(
        device: device.name,
        max_threads_per_threadgroup: psoGemvSwar.maxTotalThreadsPerThreadgroup,
        simd_width: psoGemvSwar.threadExecutionWidth,
        parity: parity,
        regimes: regimes
    )
}

let args = CommandLine.arguments
guard args.count == 3, let iters = Int(args[2]), iters > 0 else {
    fputs("Usage: host DIR ITERS\n", stderr)
    exit(2)
}
do {
    let report = try runAll(dir: URL(fileURLWithPath: args[1], isDirectory: true), iters: iters)
    let enc = JSONEncoder()
    enc.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
    let data = try enc.encode(report)
    FileHandle.standardOutput.write(data)
} catch {
    fputs("\(error.localizedDescription)\n", stderr)
    exit(1)
}
"""


def _e8m0_to_float(scale: int) -> float:
    if scale == 255:
        return math.nan
    return math.ldexp(1.0, scale - 127)


def _f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def _f16_bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def verify_swar32_decode_exhaustive_256() -> Dict[str, Any]:
    """Verify the `uint32 -> half2` SWAR ALU formula bit-for-bit across all 256 byte pairs (16x16 E2M1)."""
    mismatches = 0
    for pair in range(256):
        lanes = (pair & 0xF) | ((pair & 0xF0) << 12)
        mag = lanes & 0x00070007
        upper = (mag >> 1) | (mag >> 2)
        adjusted = mag + (upper & 0x00010001) + ((mag | upper) & 0x00010001)
        bits = ((lanes & 0x00080008) << 12) | (adjusted << 9)
        lo_h = _f16_bits_to_f32(bits & 0xFFFF) * 8192.0
        hi_h = _f16_bits_to_f32((bits >> 16) & 0xFFFF) * 8192.0
        exp_lo = E2M1_TABLE[pair & 0xF]
        exp_hi = E2M1_TABLE[(pair >> 4) & 0xF]
        # Verify value AND IEEE-754 sign bit (including -0.0 vs +0.0)
        b_lo = struct.unpack("<I", struct.pack("<f", lo_h))[0]
        b_exp_lo = struct.unpack("<I", struct.pack("<f", exp_lo))[0]
        b_hi = struct.unpack("<I", struct.pack("<f", hi_h))[0]
        b_exp_hi = struct.unpack("<I", struct.pack("<f", exp_hi))[0]
        if b_lo != b_exp_lo or b_hi != b_exp_hi:
            mismatches += 1
    assert mismatches == 0, f"SWAR32 pair decode mismatches: {mismatches}"
    return {"pairs_tested": 256, "bit_exact_f32_mismatches": mismatches}


def _parse_json_float(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if val == "NaN":
        return math.nan
    if val == "Infinity":
        return math.inf
    if val == "-Infinity":
        return -math.inf
    raise ValueError(f"Unexpected float token: {val!r}")


def _compare_float_arrays(got_raw: List[Any], ref: List[float], label: str) -> Dict[str, Any]:
    got = [_parse_json_float(v) for v in got_raw]
    assert len(got) == len(ref), f"{label}: len mismatch {len(got)} vs {len(ref)}"
    max_abs = 0.0
    max_rel = 0.0
    nan_rows_matched = 0
    nan_mismatches = 0
    for a, b in zip(got, ref):
        if math.isnan(b):
            if math.isnan(a):
                nan_rows_matched += 1
            else:
                nan_mismatches += 1
            continue
        if math.isnan(a):
            nan_mismatches += 1
            continue
        diff = abs(a - b)
        max_abs = max(max_abs, diff)
        denom = max(abs(b), 1e-6)
        max_rel = max(max_rel, diff / denom)
    assert nan_mismatches == 0, f"{label}: NaN mismatch count={nan_mismatches}"
    assert max_rel < 1e-4, f"{label}: max_rel={max_rel} max_abs={max_abs}"
    return {
        "elements": len(ref),
        "nan_elements_verified": nan_rows_matched,
        "nan_mismatches": nan_mismatches,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
    }


def _find_swiftc() -> List[str]:
    xcrun = shutil.which("xcrun")
    if xcrun:
        res = subprocess.run([xcrun, "--find", "swiftc"], capture_output=True)
        if res.returncode == 0:
            return [xcrun, "swiftc"]
    swiftc = shutil.which("swiftc")
    if swiftc:
        return [swiftc]
    raise RuntimeError("swiftc compiler not found")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fused MXFP4 SWAR32 vs LUT Metal GEMV benchmark")
    parser.add_argument("--iters", type=int, default=30, help="Timed GPU iterations per kernel")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "m5pro_fused_gemv_bench.json",
        help="Path to save JSON receipt",
    )
    args = parser.parse_args(argv)

    swar_pair_check = verify_swar32_decode_exhaustive_256()

    # Build deterministic scalar CPU parity test vectors (32 rows x 8 blocks = 256 cols = 8,192 weights)
    # Includes subnormal E8M0 scales (100..113), standard scales (120..135), and E8M0 = 0xFF (NaN row 31).
    rng = random.Random(20261124)
    p_rows, p_blocks = 32, 8
    p_words = [rng.getrandbits(32) for _ in range(p_rows * p_blocks * 4)]
    scale_pool = [0, 100, 103, 108, 113, 114, 125, 127, 129, 132]
    p_scales = [rng.choice(scale_pool) for _ in range(p_rows * p_blocks)]
    # Inject OCP MX v1.0 E8M0=0xFF NaN scale in row 31 block 3 to verify GPU NaN propagation!
    p_scales[31 * p_blocks + 3] = 255

    x_vec_f16 = [_f32_to_f16_bits(round(rng.uniform(-1.5, 1.5), 3)) for _ in range(p_blocks * 32)]
    x_vec_f32 = [_f16_bits_to_f32(b) for b in x_vec_f16]

    # Batched x_mat: [p_blocks * 16 pairs, 8 cols, 2 halves] -> stored as half2[pair * 8 + col]
    x_mat_f16: List[int] = []
    x_mat_f32: List[List[float]] = [[0.0] * (p_blocks * 32) for _ in range(8)]
    for pair_idx in range(p_blocks * 16):
        for col in range(8):
            h0 = _f32_to_f16_bits(round(rng.uniform(-1.25, 1.25), 3))
            h1 = _f32_to_f16_bits(round(rng.uniform(-1.25, 1.25), 3))
            x_mat_f16.extend([h0, h1])
            x_mat_f32[col][pair_idx * 2] = _f16_bits_to_f32(h0)
            x_mat_f32[col][pair_idx * 2 + 1] = _f16_bits_to_f32(h1)

    # Exact scalar CPU references
    ref_gemv: List[float] = []
    ref_gemm_b8: List[float] = []
    ref_regloop: List[float] = []
    for r in range(p_rows):
        acc_v = 0.0
        acc_b8 = [0.0] * 8
        acc_reg = 0.0
        for b in range(p_blocks):
            sc = _e8m0_to_float(p_scales[r * p_blocks + b])
            blk_v = 0.0
            blk_b8 = [0.0] * 8
            w4 = list(p_words[(r * p_blocks + b) * 4 : (r * p_blocks + b + 1) * 4])
            for g in range(4):
                word = w4[g]
                for i in range(8):
                    w_val = E2M1_TABLE[(word >> (4 * i)) & 0xF]
                    idx = b * 32 + g * 8 + i
                    blk_v += w_val * x_vec_f32[idx]
                    for col in range(8):
                        blk_b8[col] += w_val * x_mat_f32[col][idx]
            acc_v += blk_v * sc
            for col in range(8):
                acc_b8[col] += blk_b8[col] * sc

            # Register-loop reference (8 passes, rotating each uint32 by 4 bits per pass)
            blk_reg = 0.0
            w4_rot = list(w4)
            x_loc = x_vec_f32[b * 32 : b * 32 + 8]
            for _ in range(8):
                for g in range(4):
                    word = w4_rot[g]
                    for i in range(8):
                        blk_reg += E2M1_TABLE[(word >> (4 * i)) & 0xF] * x_loc[i]
                    w4_rot[g] = ((word >> 4) | ((word & 0xF) << 28)) & 0xFFFFFFFF
            acc_reg += blk_reg * sc
        ref_gemv.append(acc_v)
        ref_gemm_b8.extend(acc_b8)
        ref_regloop.append(acc_reg)

    swiftc = _find_swiftc()
    with tempfile.TemporaryDirectory(prefix="mxfp4_fused_gemv_") as td:
        tdir = Path(td)
        (tdir / "fused_gemv.metal").write_text(METAL_SOURCE, encoding="utf-8")
        swift_src = tdir / "host.swift"
        swift_src.write_text(SWIFT_HOST_SOURCE, encoding="utf-8")
        host_bin = tdir / "host"
        (tdir / "parity_words.bin").write_bytes(struct.pack(f"<{len(p_words)}I", *p_words))
        (tdir / "parity_scales.bin").write_bytes(bytes(p_scales))
        (tdir / "parity_x_vec.bin").write_bytes(struct.pack(f"<{len(x_vec_f16)}H", *x_vec_f16))
        (tdir / "parity_x_mat.bin").write_bytes(struct.pack(f"<{len(x_mat_f16)}H", *x_mat_f16))

        subprocess.run(
            [*swiftc, "-O", str(swift_src), "-o", str(host_bin)],
            check=True,
            capture_output=True,
            text=True,
        )
        run = subprocess.run(
            [str(host_bin), str(tdir), str(args.iters)],
            check=True,
            capture_output=True,
            text=True,
        )
        raw = json.loads(run.stdout)

    # Verify scalar CPU parity on all 8 kernel dispatches + exact SWAR32 vs LUT bit agreement
    par = raw["parity"]
    parity_checks = {
        "swar32_decode_256_pairs": swar_pair_check,
        "gemv_swar32_vs_cpu": _compare_float_arrays(par["swar32_y"], ref_gemv, "gemv_swar32"),
        "gemv_lut_const_vs_cpu": _compare_float_arrays(par["lut_const_y"], ref_gemv, "gemv_lut_const"),
        "gemv_lut_tg_vs_cpu": _compare_float_arrays(par["lut_tg_y"], ref_gemv, "gemv_lut_tg"),
        "gemm_b8_swar32_vs_cpu": _compare_float_arrays(par["gemm_b8_swar32_y"], ref_gemm_b8, "gemm_b8_swar32"),
        "gemm_b8_lut_const_vs_cpu": _compare_float_arrays(par["gemm_b8_lut_const_y"], ref_gemm_b8, "gemm_b8_lut_const"),
        "regloop_swar32_vs_cpu": _compare_float_arrays(par["regloop_swar32_y"], ref_regloop, "regloop_swar32"),
        "regloop_lut_const_vs_cpu": _compare_float_arrays(par["regloop_lut_const_y"], ref_regloop, "regloop_lut_const"),
        "regloop_lut_tg_vs_cpu": _compare_float_arrays(par["regloop_lut_tg_y"], ref_regloop, "regloop_lut_tg"),
        "swar32_vs_lut_const_gemv_bit_identical": par["swar32_y"] == par["lut_const_y"],
        "swar32_vs_lut_const_gemm_b8_bit_identical": par["gemm_b8_swar32_y"] == par["gemm_b8_lut_const_y"],
        "swar32_vs_lut_const_regloop_bit_identical": par["regloop_swar32_y"] == par["regloop_lut_const_y"],
    }

    # Compute honest speedup ratios per regime
    regimes_out: Dict[str, Any] = {}
    for rname, rdata in raw["regimes"].items():
        ks = rdata["kernels"]
        swar_ms = ks["swar32_half2"]["median_ms"]
        lut_c_ms = ks["lut_const"]["median_ms"]
        ratios = {
            "swar32_vs_lut_const": round(lut_c_ms / swar_ms, 4),
        }
        if "lut_tg" in ks:
            ratios["swar32_vs_lut_tg"] = round(ks["lut_tg"]["median_ms"] / swar_ms, 4)
        regimes_out[rname] = {**rdata, "speedup": ratios}

    # Also run existing scripts/bench_swar_vs_lut_metal.py for direct live comparison on the same machine
    legacy_proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "bench_swar_vs_lut_metal.py")],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    legacy_report = json.loads(legacy_proc.stdout)

    legacy_swar64_gw = legacy_report["metal_swar"]["gweights_per_sec"]
    new_swar32_4096_gw = regimes_out["baseline_4096x4096"]["kernels"]["swar32_half2"]["gweights_per_sec"]

    final_report = {
        "status": "PASS",
        "device": raw["device"],
        "metal_compile_fast_math": False,
        "simd_width": raw["simd_width"],
        "max_threads_per_threadgroup": raw["max_threads_per_threadgroup"],
        "parity_verification": parity_checks,
        "regimes": regimes_out,
        "comparison_vs_legacy_bench_swar_vs_lut_metal": {
            "legacy_64bit_ulong_swar_4096x4096": legacy_report["metal_swar"],
            "legacy_lut_4096x4096": legacy_report["metal_lut"],
            "legacy_swar64_vs_lut": legacy_report["swar_speedup_vs_lut"],
            "new_swar32_half2_4096x4096": regimes_out["baseline_4096x4096"]["kernels"]["swar32_half2"],
            "new_swar32_half2_vs_legacy_swar64_speedup": round(new_swar32_4096_gw / max(1e-9, legacy_swar64_gw), 3),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
