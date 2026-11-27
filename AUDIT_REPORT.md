# Scientific Rigor & Consistency Notes: `mxfp4_silicon_proof`

**Scope:** Reconciled internal audit summary for `mxfp4_silicon_proof` (`25` Lean 4.33.1 `theorem` declarations: `24` public theorems across `Proofs.lean` (`14`), `ExtendedProofs.lean` (`5`), and `Mxfp4Swar32Proof.lean` (`5`), plus `1` `private theorem packFp16x4_lane1` in `Proofs.lean`; `0 sorry`, `0` custom axioms, `0` user-invoked `native_decide`).

## 1. Trusted Computing Base (TCB) Disclosure
- **Zero `sorry`, zero custom `axiom` declarations, zero user-invoked `native_decide`.**
- **Explicit `bv_decide` TCB disclosure:** In Lean 4.33.1 (`Std.Tactic.BVDecide`), bit-blasted SAT proofs emit LRAT certificates verified by Lean's verified LRAT checker executed via compiled native evaluation (`Lean.ofReduceBool` / `Lean.trustCompiler`), which `#print axioms` reports as per-declaration axioms `<thm>._native.bv_decide.ax_1_5`. Across the `24` public theorems, `14` (`7` in `Proofs.lean`, `5` in `ExtendedProofs.lean`, `2` in `Mxfp4Swar32Proof.lean`) depend on `_native.bv_decide.ax_1_5`, while `10` public theorems (`7` in `Proofs.lean`, `3` in `Mxfp4Swar32Proof.lean`) plus `1` private helper (`packFp16x4_lane1`) depend strictly on pure kernel axioms (`[propext, Classical.choice, Quot.sound]` or `[propext, Quot.sound]`).

## 2. Prior-Art & Differential Findings
- **FLoPS (Chang, Park, Lim, Nagarakatte, arXiv:2602.15965, 2026):** Formalizes IEEE P3109 scalar floating-point formats in Lean 4 (`Fin(2^K)`, ADT, real semantics). Unlike FLoPS, `mxfp4_silicon_proof` targets OCP MX v1.0 (`E2M1 × E8M0`) and signed `FP8-E4M3` `NVFP4`, zero-LUT/zero-branch SWAR bit-vector circuits, Mach-O ARM64 disassembly auditing, and differential checks against Apple Silicon runtimes.
- **Production Quantization Bugs (isolated models in `Mxfp4Swar32Proof.lean`):**
  1. **`Apple MLX 0.32.4` (`mode="mxfp4"`):** `E8M0 = 0xFF` decodes to `bfloat16 +Inf` (`0x7F80`), yielding `±Inf` on `14/16` nibbles (`[[inf]]` in `mx.quantized_matmul`).
  2. **`llama.cpp b12631` (`GGML_TYPE_MXFP4 = 39`):** `(scale - 1) << 23` maps `0xFF` to finite `2^127` on `0b0001` instead of `NaN` (`llamacppB12631HalfScaleFp32Bits` clamps `scale < 2` for the isolated `0xFF` witness).
  3. **`llama.cpp b12631` (`GGML_TYPE_NVFP4 = 40`):** `0x7F` flushes to `+0.0` and `0xFF` decodes to `+480.0` (malformed unsigned `UE4M3` high-bit handling, distinct from signed `FP8-E4M3`; `llamacppB12631Nvfp4ScaleToFp16Buggy` simplifies `e = 0` subnormals to `0x1800` for the isolated `0x7F`/`0xFF` witness).

## 3. Theorem Depth Audit (`24` Public + `1` Private Helper = `25` Lean `theorem` Declarations)
| Group | Theorems | Depth Assessment |
|---|---:|---|
| Universal 4-Lane 64-Bit Bit-Identity (`MXFP4`, `NVFP4`) | 6 | **High:** compositional `BitVec 64` homomorphism + exhaustive scalar RNE (`2^24` states) |
| Universal 2-Lane 32-Bit SWAR Bit-Identity & Isolation (`Mxfp4Swar32Proof.lean`) | 2 | **High:** full Binary16 `BitVec 32` 2-lane SWAR (`2^16` states) + cross-lane isolation (distinct from pre-scaled FP32 Metal GEMV) |
| Cross-Lane Isolation, Equivariance, Monotonicity & Split-Half Extraction | 6 | **High:** universal non-interference (`mxfp4`, `nvfp4`), sign-XOR equivariance, magnitude monotonicity, pointwise `ggml` split-half extraction equality |
| IEEE-754 & OCP Corner Laws (+ `1` private helper `packFp16x4_lane1`) | 4 (+1) | **Medium-High:** universal `±0.0`, `E8M0=0xFF` qNaN, signed `FP8-E4M3` NaN/max, RNE tie-to-even subnormals (pure kernel) |
| Constructive Bug Falsifiers (`3` classic + `3` runtime models) | 6 | **Targeted Witnesses:** concrete counterexamples; all `6` discharge in pure kernel (`[propext, Quot.sound]`, zero `_native`) |
| Hostile 1-Bit Mutations (`verify_all.py`) | 5/5 rejected | **Mutation Gate:** confirms `bv_decide` emits explicit counterexamples on Hamming-1 circuit faults |

## 4. Measured Hardware & Verification Summary (Apple M5 Pro)
- **External CLI Dequant Receipt (`benchmarks/m5pro_swar32_bench.json`, external `mxfp4-swar` CLI not shipped in-repo, `1,048,576` words × 30 iters):** `172.25 GB/s` (`0.2207 ms` median) vs `144.23 GB/s` (`0.2635 ms`) for LUT (`1.194x`, `match: true`).
- **Fused Register-Resident Metal GEMV / Batched GEMM (`scripts/bench_fused_gemv_swar_vs_lut_metal.py` -> `benchmarks/m5pro_fused_gemv_bench.json`, `fastMathEnabled = false`, 30 serial interleaved iters, `max_rel < 1e-4` vs binary64 Python scalar reference, matching JSON-serialized FP32/NaN values):**
  - `cold_dram_gemv` (`4096 × 14336 × 4` banks = `119 MB` >> SLC/L2): `swar32_half2` `125.48 GWeights/s` (`66.76 GB/s`, `0.4680 ms`) vs `lut_const` `127.42 GWeights/s` (`0.985x` parity).
  - `batched_gemm_b8` (`4096 × 4096 × B=8`, 4 banks `34 MB`): `swar32_half2` `364.17 GWeights/s` (`0.3686 ms`) vs `lut_const` `351.20 GWeights/s` (`1.037x`).
  - `baseline_4096x4096` (`8.5 MB`, vs `scripts/bench_swar_vs_lut_metal.py`): `gemv_mxfp4_swar32` `81.11 GWeights/s` beats 64-bit `ulong` `mul_mv_mxfp4_f32_swar` (`16.40 GWeights/s`) by `4.945x` (`0.930x` vs `lut_const` `87.18 GWeights/s`).
  - `compute_bound_reg_loop` (`1024 × 2048 × 32` rotated passes, 0 DRAM): `swar32_half2` (`165.57 GWeights/s`) trails `lut_const` (`221.21 GWeights/s`, `0.749x`) and `lut_tg` (`351.59 GWeights/s`, `0.471x`).
- **Shipped C99 Header & ARM64 Batch Sweep (`verify_all.py`):** `include/mxfp4_swar_ggml.h` passes `clang -O3 -std=c99 -Wall -Wextra -Werror` with `0` mismatches across `4,096` scalar states/format and `131,072` mixed-lane packed4 blocks; `mxfp4_swar_metal.py` batch C99 SWAR measures `~0.94–0.99 GWeights/s` (`4,194,304` weights).
