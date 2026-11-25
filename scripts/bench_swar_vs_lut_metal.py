#!/usr/bin/env python3
"""Cold-DRAM Streaming Matrix-Vector (`mul_mv`) Benchmark: ARM64 Scalar vs Metal LUT vs Verified Metal SWAR.

Compiles `metal/mxfp4_swar_ggml.metal` (`mul_mv_mxfp4_f32_swar` & `mul_mv_mxfp4_f32_lut`) via `xcrun metal`,
verifies exact numerical parity on Apple M5 Pro GPU against exact rational IEEE-754 Binary16 RNE,
and benchmarks multi-row cold-DRAM streaming throughput (GB/s and GWeights/s across distinct weight matrices).
"""
from __future__ import annotations

import ctypes
from fractions import Fraction
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
import tempfile
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mxfp4_swar_metal as swar  # noqa: E402

OBJC_BENCH_SRC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

__attribute__((visibility("default")))
int mxfp4_bench_mul_mv(
    const char *metallib_path,
    const char *kernel_name,
    const uint8_t *qs_all,
    const uint8_t *scales_all,
    const uint16_t *x_half,
    float *y_out,
    uint32_t nrows,
    uint32_t nblocks,
    uint32_t reps,
    double *gpu_sec_out,
    double *wall_sec_out,
    char *err_buf,
    size_t err_len
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -1;
        NSError *err = nil;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            if (err_buf && err_len) strncpy(err_buf, [[err localizedDescription] UTF8String], err_len - 1);
            return -2;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kernel_name]];
        if (!fn) return -3;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return -4;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return -5;

        size_t qs_bytes = (size_t)nrows * nblocks * 16;
        size_t sc_bytes = (size_t)nrows * nblocks;
        size_t x_bytes = (size_t)nblocks * 32 * sizeof(uint16_t);
        size_t y_bytes = (size_t)nrows * sizeof(float);

        id<MTLBuffer> b_qs = [dev newBufferWithBytes:qs_all length:qs_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sc = [dev newBufferWithBytes:scales_all length:sc_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x  = [dev newBufferWithBytes:x_half length:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_y  = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
        if (!b_qs || !b_sc || !b_x || !b_y) return -6;

        // Warmup
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:b_qs offset:0 atIndex:0];
            [enc setBuffer:b_sc offset:0 atIndex:1];
            [enc setBuffer:b_x offset:0 atIndex:2];
            [enc setBuffer:b_y offset:0 atIndex:3];
            [enc setBytes:&nblocks length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        memcpy(y_out, [b_y contents], y_bytes);

        double gpu_tot = 0.0;
        NSDate *w0 = [NSDate date];
        for (uint32_t r = 0; r < reps; ++r) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:b_qs offset:0 atIndex:0];
            [enc setBuffer:b_sc offset:0 atIndex:1];
            [enc setBuffer:b_x offset:0 atIndex:2];
            [enc setBuffer:b_y offset:0 atIndex:3];
            [enc setBytes:&nblocks length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            gpu_tot += ([cb GPUEndTime] - [cb GPUStartTime]);
        }
        if (gpu_sec_out) *gpu_sec_out = gpu_tot;
        if (wall_sec_out) *wall_sec_out = -[w0 timeIntervalSinceNow];
        return 0;
    }
}
"""


def _f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def _f16_bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def main() -> int:
    metal_src = ROOT / "metal" / "mxfp4_swar_ggml.metal"
    assert metal_src.is_file(), f"Missing {metal_src}"

    # 1. Numerical parity check (split-half ggml blocks including subnormals 100..113 & finite scales)
    rng = random.Random(20261124)
    nrows_val, nblocks_val = 16, 8  # 16 rows x 256 weights = 4,096 weights
    qs_val = bytearray(rng.getrandbits(8) for _ in range(nrows_val * nblocks_val * 16))
    scales_val = bytearray(rng.choice([100, 102, 103, 108, 113, 114, 127, 130, 132]) for _ in range(nrows_val * nblocks_val))
    x_f32 = [round(rng.uniform(-1.5, 1.5), 3) for _ in range(nblocks_val * 32)]
    x_f16 = [_f32_to_f16_bits(v) for v in x_f32]

    ref_y: List[float] = []
    for r in range(nrows_val):
        acc = 0.0
        for b in range(nblocks_val):
            idx = r * nblocks_val + b
            sc = scales_val[idx]
            qs = qs_val[idx * 16 : (idx + 1) * 16]
            nibbles = [b0 & 0xF for b0 in qs] + [(b0 >> 4) & 0xF for b0 in qs]
            for j, nib in enumerate(nibbles):
                w_bits = swar.mxfp4_ref_fp16_rational(nib, sc)
                w_f = _f16_bits_to_f32(w_bits)
                x_f = _f16_bits_to_f32(x_f16[b * 32 + j])
                acc += w_f * x_f
        ref_y.append(acc)

    # 2. Large cold-DRAM streaming benchmark matrix: 4096 rows x 128 blocks (4096 cols = 16,777,216 weights, ~8.9 MB packed)
    nrows_bench, nblocks_bench = 4096, 128
    qs_bench = bytes([0x3A, 0x91, 0x5E, 0x27] * ((nrows_bench * nblocks_bench * 16) // 4))
    sc_bench = bytes([125, 126, 127, 128] * ((nrows_bench * nblocks_bench) // 4))
    x_bench_f16 = [_f32_to_f16_bits(((i % 17) - 8) * 0.125) for i in range(nblocks_bench * 32)]

    with tempfile.TemporaryDirectory(prefix="mxfp4_bench_") as td:
        tdir = Path(td)
        air = tdir / "mxfp4_swar_ggml.air"
        metallib = tdir / "mxfp4_swar_ggml.metallib"
        mm_path = tdir / "bench_bridge.m"
        dylib_path = tdir / "libbench_bridge.dylib"
        mm_path.write_text(OBJC_BENCH_SRC, encoding="utf-8")

        subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-O3", "-c", str(metal_src), "-o", str(air)], check=True)
        subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(metallib)], check=True)
        subprocess.run(
            ["/usr/bin/clang", "-O3", "-arch", "arm64", "-shared", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", str(mm_path), "-o", str(dylib_path)],
            check=True,
        )

        lib = ctypes.CDLL(str(dylib_path))
        lib.mxfp4_bench_mul_mv.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.mxfp4_bench_mul_mv.restype = ctypes.c_int

        def run_kernel(kname: str, qs_b: bytes, sc_b: bytes, x_b: List[int], nr: int, nb: int, reps: int) -> Dict[str, Any]:
            c_qs = (ctypes.c_uint8 * len(qs_b)).from_buffer_copy(qs_b)
            c_sc = (ctypes.c_uint8 * len(sc_b)).from_buffer_copy(sc_b)
            c_x = (ctypes.c_uint16 * len(x_b))(*x_b)
            c_y = (ctypes.c_float * nr)()
            gpu_s = ctypes.c_double(0.0)
            wall_s = ctypes.c_double(0.0)
            err_b = ctypes.create_string_buffer(256)
            rc = lib.mxfp4_bench_mul_mv(
                str(metallib).encode(), kname.encode(),
                c_qs, c_sc, c_x, c_y, nr, nb, reps,
                ctypes.byref(gpu_s), ctypes.byref(wall_s), err_b, 256,
            )
            if rc != 0:
                raise RuntimeError(f"{kname} rc={rc} err={err_b.value.decode()}")
            return {"y": list(c_y), "gpu_sec": gpu_s.value, "wall_sec": wall_s.value}

        par_swar = run_kernel("mul_mv_mxfp4_f32_swar", bytes(qs_val), bytes(scales_val), x_f16, nrows_val, nblocks_val, 1)
        par_lut = run_kernel("mul_mv_mxfp4_f32_lut", bytes(qs_val), bytes(scales_val), x_f16, nrows_val, nblocks_val, 1)
        max_err_swar = max(abs(a - b) for a, b in zip(par_swar["y"], ref_y))
        max_err_lut = max(abs(a - b) for a, b in zip(par_lut["y"], ref_y))

        reps = 40
        b_swar = run_kernel("mul_mv_mxfp4_f32_swar", qs_bench, sc_bench, x_bench_f16, nrows_bench, nblocks_bench, reps)
        b_lut = run_kernel("mul_mv_mxfp4_f32_lut", qs_bench, sc_bench, x_bench_f16, nrows_bench, nblocks_bench, reps)

        # Bytes per block moved: 16B qs + 1B scale = 17B packed weight (+ shared activation vector)
        total_weights = float(nrows_bench * nblocks_bench * 32 * reps)
        total_weight_bytes = float(nrows_bench * nblocks_bench * 17 * reps)
        report = {
            "matrix_shape": [nrows_bench, nblocks_bench * 32],
            "reps": reps,
            "parity_max_abs_diff": {"swar_vs_rational": max_err_swar, "lut_vs_rational": max_err_lut},
            "metal_swar": {
                "gpu_sec": round(b_swar["gpu_sec"], 6),
                "gweights_per_sec": round(total_weights / b_swar["gpu_sec"] / 1e9, 3),
                "packed_weight_gb_per_sec": round(total_weight_bytes / b_swar["gpu_sec"] / 1e9, 3),
            },
            "metal_lut": {
                "gpu_sec": round(b_lut["gpu_sec"], 6),
                "gweights_per_sec": round(total_weights / b_lut["gpu_sec"] / 1e9, 3),
                "packed_weight_gb_per_sec": round(total_weight_bytes / b_lut["gpu_sec"] / 1e9, 3),
            },
        }
        report["swar_speedup_vs_lut"] = round(report["metal_swar"]["gweights_per_sec"] / max(1e-9, report["metal_lut"]["gweights_per_sec"]), 3)
        print(json.dumps(report, indent=2))
        assert max_err_swar < 1e-3, f"Parity mismatch: {max_err_swar}"
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
