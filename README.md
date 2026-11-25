# `mxfp4_silicon_proof` — Machine-Checked OCP `MXFP4` & `NVFP4` SWAR Arithmetic and Differential Conformance Proofs (Lean 4.33.1)

Formal **Lean 4.33.1** bit-vector specification and machine-checked verification (**24 theorems** across `Proofs.lean`, `ExtendedProofs.lean`, and `Mxfp4Swar32Proof.lean`: `0 sorry`, `0` custom `axiom`, `0` user-invoked `native_decide`) paired with zero-LUT, zero-branch C99/ARM64 and Apple Metal SWAR decoders and exhaustive 4,096-state differential conformance testing for **OCP Microscaling (`MX`) v1.0** (`E2M1 × E8M0`) and `NVFP4` (`E2M1 × FP8-E4M3`) binary block formats.

---

## 1. Scope, Threat Model & Trust Boundary

Sub-byte microscaling binary formats (`MXFP4`, `NVFP4`) are used across compressed numerical storage, compiler backends, hardware accelerators, and quantized tensor runtimes. Ad-hoc bit-unpackers routinely fail on edge-case IEEE-754 Binary16 / OCP MX v1.0 rules—inflating subnormal `E2M1 = 0b0001` (`0.5`) by `2x`, flushing Binary16 denormals, turning reserved `NaN` scale bytes (`E8M0 = 0xFF`, `FP8-E4M3 ∈ {0x7F, 0xFF}`) into finite values or `±Inf`, or leaking cross-lane arithmetic carries in packed registers.

- **Security & Integrity Threat Model (`untrusted binary block -> validator -> checked decoder`):**
  1. **Silent Finite-Value Corruption:** When a decoder maps `E8M0 = 0xFF` to finite `±2^127` (`~1.7014e38`) or maps invalid `UE4M3` byte `0xFF` to phantom finite `+480.0` (exceeding max OCP E4M3 `448.0`) or flushes `0x7F` to `+0.0`, corrupted binary payloads pass downstream range/NaN checks undetected.
  2. **Boundary Separation:** Format loaders/validators must reject prohibited out-of-format scale/padding encodings (e.g., `UE4M3 >= 0x7F` or `E8M0 = 0xFF` in validated model payloads), while direct element decoders (`to_float` / SWAR primitives) must deterministically return canonical quiet `NaN` (`0x7E00` in Binary16) and preserve IEEE-754 `roundTiesToEven` (RNE) and signed zero (`±0.0`) across all 4,096 `(nibble, scale)` states.
- **Empirical Numerical Case Studies:** Applying the Lean specification as an exhaustive 4,096-state differential oracle against shipping open-source numerical libraries uncovered three concrete specification violations (`Apple MLX 0.32.4` `E8M0 = 0xFF -> ±Inf`, and `llama.cpp b12631` `MXFP4 0xFF -> finite ±2^127` & `NVFP4 0x7F -> +0.0 / 0xFF -> +480.0`), motivating standalone upstream bug reports and minimal C++/Metal fixes outside this repository.

---

## 2. Explicit Trusted Computing Base (TCB) & `#print axioms` Disclosure

This repository enforces **`0 sorry`**, **`0` custom `axiom` declarations**, and **`0` user-invoked `native_decide`**. Every theorem's exact dependency footprint was audited directly via `#print axioms` in Lean 4.33.1:

- **14 Universal Bit-Vector Theorems via `Std.Tactic.BVDecide` (`_native.bv_decide.ax_1_5` / `Lean.ofReduceBool`-class `Lean.trustCompiler` TCB):**
  Bit-blasted SAT proofs verified by Lean 4's compiled LRAT reflection checker (`#print axioms` reports `[propext, Classical.choice, Quot.sound, <thm>._native.bv_decide.ax_1_5]`):
  - **`Proofs.lean` (`7` declarations):**
    1. `Mxfp4SiliconProofs.mxfp4_swar_lane0_eq`
    2. `Mxfp4SiliconProofs.mxfp4_swar_lane_homomorphism`
    3. `Mxfp4SiliconProofs.mxfp4_swar_unpack4_universal_bit_identity`
    4. `Mxfp4SiliconProofs.nvfp4_swar_lane0_eq`
    5. `Mxfp4SiliconProofs.nvfp4_swar_lane_homomorphism`
    6. `Mxfp4SiliconProofs.nvfp4_swar_unpack4_universal_bit_identity`
    7. `Mxfp4SiliconProofs.mxfp4_swar_zero_cross_lane_interference` *(transitively via `mxfp4_swar_unpack4_universal_bit_identity`)*
  - **`ExtendedProofs.lean` (`5` declarations):**
    8. `Mxfp4ExtendedProofs.nvfp4_swar_zero_cross_lane_interference`
    9. `Mxfp4ExtendedProofs.mxfp4_sign_flip_equivariance`
    10. `Mxfp4ExtendedProofs.nvfp4_sign_flip_equivariance`
    11. `Mxfp4ExtendedProofs.mxfp4_positive_magnitude_monotone`
    12. `Mxfp4ExtendedProofs.ggml_split_half_repack_bijection`
  - **`Mxfp4Swar32Proof.lean` (`2` declarations):**
    13. `Mxfp4Swar32Proof.mxfp4_swar32_unpack2_universal_bit_identity`
    14. `Mxfp4Swar32Proof.mxfp4_swar32_zero_cross_lane_interference`

- **10 Pure-Kernel Theorems (Zero `_native.bv_decide.ax_*`, Zero `Lean.ofReduceBool`, Zero `Lean.trustCompiler`):**
  Discharged exclusively within Lean's foundational kernel:
  - **`Proofs.lean` — 4 Corner Laws:**
    15. `Mxfp4SiliconProofs.mxfp4_signed_zero_exact` — `[propext, Classical.choice, Quot.sound]`
    16. `Mxfp4SiliconProofs.mxfp4_nan_scale_canonical` — `[propext, Classical.choice, Quot.sound]`
    17. `Mxfp4SiliconProofs.nvfp4_nan_and_max_finite_exact` — `[propext, Classical.choice, Quot.sound]`
    18. `Mxfp4SiliconProofs.mxfp4_subnormal_rne_ties_exact` — `[propext, Quot.sound]`
  - **`Proofs.lean` — 3 Classic SWAR Bug Falsifiers:**
    19. `Mxfp4SiliconProofs.bug1_subnormal_e2m1_and_fp16_denormal_clobber` — `[propext, Quot.sound]`
    20. `Mxfp4SiliconProofs.bug2_e8m0_nan_scale_wraps_to_finite` — `[propext, Quot.sound]`
    21. `Mxfp4SiliconProofs.bug3_unmasked_swar_cross_lane_carry_flips_sign` — `[propext, Quot.sound]`
  - **`Mxfp4Swar32Proof.lean` — 3 Live Production-Bug Witnesses (`[propext, Quot.sound]`):**
    22. `Mxfp4Swar32Proof.bug_mlx_0_32_4_e8m0_0xff_is_bf16_pos_inf` — `[propext, Quot.sound]`
    23. `Mxfp4Swar32Proof.bug_llamacpp_b12631_mxfp4_0xff_finite_2pow127` — `[propext, Quot.sound]`
    24. `Mxfp4Swar32Proof.bug_llamacpp_b12631_nvfp4_0x7f_zero_and_0xff_phantom_480` — `[propext, Quot.sound]`

---

## 3. Mathematical Specification (`Mxfp4Spec.lean`)

All conversions implement **IEEE-754-2019 Binary16 `roundTiesToEven` (RNE)**:

1. **`FP4-E2M1` (`BitVec 4`, OCP MX v1.0 Section 5.3.3, `bias = 1`, no Inf/NaN):**
   - Signed zero: `0b0000 -> +0.0` (`0x0000`), `0b1000 -> -0.0` (`0x8000`).
   - Subnormal: `0b0001 -> +0.5`, `0b1001 -> -0.5` (`±1.0 × 2⁻¹`).
   - Normal (`e ∈ {1, 2, 3}`): `(-1)^s × (1 + m/2) × 2^(e - 1)` (`±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0`).
2. **`MXFP4` (`E2M1 × E8M0 -> Binary16`, OCP MX v1.0 Section 5.4.1):**
   - `E8M0 = 0xFF` (`2^NaN`): maps all 16 `E2M1` codes (including `±0.0`) to canonical quiet `NaN` (`0x7E00`).
   - Finite `E8M0 ∈ [0..254]` (`2^(scale - 127)`): exact Binary16 overflow (`±Inf` at `>= 65,520`), normal encoding (`-14 <= unbiasedExp <= 15`), block-parallel subnormal RNE (`-25 <= unbiasedExp <= -15`, `E8M0 ∈ [100..113]`), and signed-zero underflow (`unbiasedExp <= -26`).
3. **`NVFP4` (`E2M1 × FP8-E4M3 -> Binary16`, OFP8 / OCP E4M3 `bias = 7`):**
   - Block-level microscaling prior to optional tensor-level FP32 scale: `FP8-E4M3 ∈ {0x7F, 0xFF}` maps to canonical quiet `NaN` (`0x7E00`), while `0x7E` / `0xFE` remain finite `±448.0` (max block-scaled weight `±2,688.0 = 0x6940 / 0xE940`).

---

## 4. Zero-LUT, Zero-Branch SWAR Architecture & Verification (`verify_all.py`)

Rather than table gathers (`tbl` / shared-memory LUTs) or per-lane shift branches, `mxfp4SwarUnpack4` (4 lanes in `uint64_t`) and `mxfp4Swar32Unpack2` (2 lanes in `uint32_t`) exploit uniform twice-magnitude decomposition across packed lanes with borrow-free per-lane masking (`swarMask16(b) = ((b << 15) - b) | (b << 15)`):

- **Layer 1 (Hygiene & Privacy):** Confirms zero `sorry` / `native_decide` / custom `axiom`, strict import allowlist, zero `>= 9`-digit runs, zero host user path literals, and zero `__pycache__`.
- **Layer 2 (Lean 4.33.1 Kernel & Axiom Audit):** Verifies `Mxfp4Spec.lean` + `Proofs.lean` (`< 12.0s` cold compile SLA) and validates all `#print axioms` outputs; `lake build` compiles all 4 library targets (`Mxfp4Spec`, `Proofs`, `ExtendedProofs`, `Mxfp4Swar32Proof`) with `0` errors.
- **Layer 3 (ARM64 Mach-O Disassembly Audit):** Compiles standalone C99 `.dylib` via `clang -O3 -arch arm64 -shared` and checks `/usr/bin/otool -tv` on `_mxfp4_swar_unpack4_u64` (`121` instructions, `0` branches, `0` memory loads) and `_nvfp4_swar_unpack4_u64` (`110` instructions, `0` branches, `0` memory loads).
- **Layer 4 (Exhaustive Bit-Parity & Hardware Benchmarks):** Sweeps all `4,096` `MXFP4` + `4,096` `NVFP4` scalar states plus `262,144` packed 4-lane blocks (`1,048,576` lanes) on ARM64 CPU and Apple M5 Pro Metal GPU (`0` bit mismatches).
- **Layer 5 (Hostile 1-Bit Mutation Matrix):** Applies `5 / 5` single-bit (`Hamming distance == 1`) mutations to `Mxfp4Spec.lean` after verifying the unmutated baseline passes (`rc == 0`), confirming Lean `bv_decide` rejects all `5 / 5` with explicit counterexamples.

### Measured Apple M5 Pro Hardware Summary

See [AUDIT_REPORT.md](AUDIT_REPORT.md) and [pr_patches/UPSTREAM_PR_NOTES.md](pr_patches/UPSTREAM_PR_NOTES.md) for full details and comparison with 2026 literature (*FLoPS*, `arXiv:2602.15965`):
- **Standalone 32-bit `uint32 -> half2` Metal Dequant (`benchmarks/m5pro_swar32_bench.json`, `1,048,576` words × 30 iters):** `172.25 GB/s` (`0.2207 ms` median) vs `144.23 GB/s` (`0.2635 ms`) for constant LUT (`1.194x` speedup, `match: true`).
- **Fused Metal GEMV / Batched GEMM (`benchmarks/m5pro_fused_gemv_bench.json`, `fastMathEnabled = false`, 30 interleaved iters, bit-identical FP32 output):**
  - Batched `B = 8` GEMM (`4096 × 4096 × 8`, 4 banks `34 MB`): `364.17 GWeights/s` vs `351.20 GWeights/s` LUT (`1.037x`).
  - Cold-DRAM GEMV (`4096 × 14336 × 4` banks = `119 MB` >> SLC/L2): `125.48 GWeights/s` (`66.76 GB/s`) vs `127.42 GWeights/s` LUT (`0.985x` parity, zero LUT/TG SRAM); `4.945x` faster than legacy 64-bit `ulong` SWAR (`81.11` vs `16.40 GWeights/s` at `4096 × 4096`).
  - Honest ALU-bound limit (`1024 × 2048 × 32` zero-DRAM register loop): `swar32_half2` (`165.57 GWeights/s`) trails `lut_const` (`221.21 GWeights/s`, `0.749x`) and `lut_tg` (`351.59 GWeights/s`, `0.471x`).
- **ARM64 CPU (`524,288` weights × 40 reps):** `0.083 GWeights/s` (`MXFP4`, `0.72x` vs table-based `to_float`) and `0.059 GWeights/s` (`NVFP4`, `0.48x`) — documenting constant-time, zero-LUT, enclave/RTL-safe exactness rather than raw scalar throughput.

---

## 5. Reproducible Verification

```bash
lake build
lake env lean Proofs.lean
lake env lean ExtendedProofs.lean
lake env lean Mxfp4Swar32Proof.lean
PYTHONDONTWRITEBYTECODE=1 python3 -B verify_all.py
```

---

## 6. Artifact Provenance & License (Policy 2.0)

- **License:** MIT License ([LICENSE](LICENSE)), Copyright (c) 2026 Ernesto (BIOS Research Lab).
- **Provenance & Scope:** This is an open-source, standalone formal verification and deterministic arithmetic library with zero external agent-framework dependencies. Earlier specification drafting and verification scripts incorporated AI coding assistance; all formal claims are mechanically verified by Lean 4.33.1 (`lake build` / `#print axioms`) and deterministic hardware/Python verification suites. Upstream runtime bug fixes for external libraries are maintained separately from this repository.
