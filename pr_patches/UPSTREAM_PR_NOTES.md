# Upstream Engineering & Pure-Kernel Bug Witness Notes (`ml-explore/mlx` & `ggml-org/llama.cpp`)

**Scope:** Formal pure-kernel Lean 4.33.1 production bug witnesses (`Mxfp4Swar32Proof.lean`), exhaustive 4,096-state differential findings, and live **Apple M5 Pro Metal GPU** hardware measurements.

> **Patch Quarantine Note:** Early unified SWAR draft patches were moved out of this repository into cold archive quarantine following cross-family maintainer review. Standalone runtime bug fixes for `ml-explore/mlx` and `ggml-org/llama.cpp` are maintained as focused, minimal correctness branches directly against upstream `HEAD` without mixing unrequested Metal SWAR refactors.

---

## 1. Three Formal Pure-Kernel Bug Witnesses (`Mxfp4Swar32Proof.lean`)

All three production specification violations below discharge in Lean 4.33.1's **pure kernel** (`[propext, Quot.sound]`, zero `_native.bv_decide.ax_*`, zero `Lean.ofReduceBool`, zero `Lean.trustCompiler`) and are reproduced by exhaustive 4,096-state `(E2M1 × scale)` differential sweeps:

| Target | Upstream File & Symbol | Lean 4 Pure-Kernel Theorem (`Mxfp4Swar32Proof.lean`) | Observed Bug vs OCP MX v1.0 / FP8-E4M3 |
|---|---|---|---|
| **Apple MLX 0.32.4** (`mode="mxfp4"`, GPU & CPU) | `mlx/backend/metal/kernels/fp8.h` (`struct fp8_e8m0`) | `bug_mlx_0_32_4_e8m0_0xff_is_bf16_pos_inf` | `uint16(0xFF) << 7 = 0x7F80` (`bfloat16 +Inf`) instead of `qNaN` (`0x7FC0` / Binary16 `0x7E00`). Produces `14 / 4,096` mismatches and `[[inf]]` in `mx.quantized_matmul` (resolved upstream in PR `#4756`; note `244` finite-scale CPU FP16 mismatches remain separate). |
| **llama.cpp b12631** (`GGML_TYPE_MXFP4 = 39`) | `ggml/src/ggml-impl.h` (`ggml_e8m0_to_fp32_half`), `ggml/src/ggml-quants.c` | `bug_llamacpp_b12631_mxfp4_0xff_finite_2pow127` | `(0xFF - 1) << 23 = 0x7F000000` (finite FP32 `+2^127 ≈ 1.7014e38`), corrupting `E2M1 = 0b0001` (`+0.5`) to finite `2^127` instead of `NaN` (`16 / 4,096` `0xFF` mismatches + `255` `-0.0` sign losses). |
| **llama.cpp b12631** (`GGML_TYPE_NVFP4 = 40`) | `ggml/src/ggml-impl.h` (`ggml_ue4m3_to_fp32`), `ggml/src/ggml-quants.c` (`ggml_validate_row_data`) | `bug_llamacpp_b12631_nvfp4_0x7f_zero_and_0xff_phantom_480` | Guards only `scale == 0x7F` (flushing to `+0.0` instead of `NaN`), letting `scale == 0xFF` decode as phantom finite `+480.0` (`0x5F80` in Binary16; `+2880.0` with `E2M1 = 0b0111`), violating OCP FP8-E4M3 max finite `448.0`. |

---

## 2. Live Apple M5 Pro Metal GPU Benchmarks

All GPU timings were measured with Metal hardware command-buffer timestamps (`gpuEndTime - gpuStartTime`) on **Apple M5 Pro** (`simd_width = 32`, `max_threads_per_threadgroup = 1024`) with bit-exact scalar CPU verification (`0` mismatches, including OCP `E8M0 = 0xFF -> qNaN` propagation).

### 2.1 Standalone Streaming Dequantization (`benchmarks/m5pro_swar32_bench.json`)
Command: `mxfp4-swar bench --words 1048576 --iters 30 --json` (`8,388,608` E2M1 weights / dispatch):
- **`mxfp4_dequant_swar` (`uint32 -> half2` SWAR):** median **`0.2207 ms`** (`min 0.1172 ms`), **`172.25 GB/s`**, `match: true`
- **`mxfp4_dequant_lut` (`constant float[16]` LUT):** median **`0.2635 ms`** (`min 0.1110 ms`), **`144.23 GB/s`**, `match: true`
- **Measured speedup (`swar` vs `lut`):** **`1.194x`** (`+19.4%` throughput with zero LUT table).

### 2.2 Fused Register-Resident GEMV & Batched GEMM (`benchmarks/m5pro_fused_gemv_bench.json`)
Round-robin interleaved dispatches (`30` iterations, `fastMathEnabled = false`, 4-rows/TG barrier-free simdgroup layout, bit-identical FP32 output between `swar32_half2` and `lut_const` across all regimes):

| Regime | Matrix / Pool | `swar32_half2` (`uint32 -> half2`) | `lut_const` (`constant float[16]`) | `lut_tg` (`threadgroup float[16]`) | `swar32` vs `lut_const` |
|---|---|---:|---:|---:|---:|
| **Cold-DRAM Streaming GEMV** | `4096 × 14336` × 4 banks (`119 MB` >> SLC/L2) | `125.48 GWeights/s` (`66.76 GB/s`, `0.4680 ms`) | `127.42 GWeights/s` (`67.79 GB/s`, `0.4608 ms`) | `128.11 GWeights/s` (`68.15 GB/s`, `0.4584 ms`) | **`0.985x`** (within 1.5% parity) |
| **Batched Fused GEMM (`B = 8`)** | `4096 × 4096 × 8` × 4 banks (`34 MB`) | **`364.17 GWeights/s`** (`0.3686 ms`, min `0.2074 ms`) | `351.20 GWeights/s` (`0.3822 ms`, min `0.2449 ms`) | — | **`1.037x`** (`+3.7%` faster; `+18%` on min) |
| **Warm `4096 × 4096` GEMV** (vs legacy `bench_swar_vs_lut_metal.py`) | `4096 × 4096` × 1 bank (`8.5 MB`) | `81.11 GWeights/s` (`0.2068 ms`) vs legacy 64-bit `ulong` SWAR `16.40 GWeights/s` (**`4.945x`** faster) | `87.18 GWeights/s` (`0.1924 ms`) | `101.80 GWeights/s` (`0.1648 ms`) | **`0.930x`** |
| **Synthetic Tight Register Loop** (`32` rotated passes, 0 DRAM) | `1024 × 2048 × 32` (`1.06 MB`) | `165.57 GWeights/s` (`0.4053 ms`) | `221.21 GWeights/s` (`0.3034 ms`) | `351.59 GWeights/s` (`0.1909 ms`) | **`0.749x`** (honest ALU-bound trade-off) |

### 2.3 Engineering Takeaways
1. **Scale/Validator Correctness Fixes (`0xFF -> qNaN` for `E8M0`, `>= 0x7F -> qNaN` / reject for `UE4M3`)** should be submitted as minimal standalone correctness fixes with full regression coverage.
2. **Accumulation Safety in Pre-Scaled 32-bit SWAR:** When accumulating `2^-13 * E2M1` inner products per 32-element block, callers must rescale as `(blk_sum * 8192.0f) * scale` rather than precomputing `8192.0f * scale` (which overflows FP32 at `E8M0 >= 0xF2`, i.e., `2^115`).
3. **Where 32-bit `uint32 -> half2` SWAR shines vs LUT:** Beats constant LUT on standalone Metal dequantization (**`1.194x`**) and batched multi-vector `B = 8` fused GEMM (**`1.037x`**), and achieves **`0.985x`** parity on `119 MB` cold-DRAM streaming GEMV while requiring **zero LUT memory, zero threadgroup SRAM allocation, zero `threadgroup_barrier`, and zero branches**. In purely compute-bound tight register loops with zero DRAM latency, a 64-byte `threadgroup` LUT remains faster (`351.59` vs `165.57 GWeights/s`).
