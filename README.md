# `mxfp4_silicon_proof` — Machine-Checked OCP `MXFP4` & `NVFP4` SWAR Arithmetic and Differential Conformance Proofs (Lean 4.36.0 Pure Kernel)

> **Interactive Fault Map (Live):** [The Red Wall — 244 Apple MLX 0.32.5 MXFP4 CPU FP16 Faults](https://biosxdelirium.github.io/mxfp4-silicon-proof/) · **10-Second Local Check on Any Mac (zero manual venv setup with `uvx`, or pipe into any Python that has `mlx`):**
> ```bash
> uvx --from "git+https://github.com/BIOSxDELIRIUM/mxfp4-silicon-proof.git" --with mlx mxfp4-audit
> ```
> Or inside an existing `mlx` Python environment (`python3 -m pip install "git+https://github.com/BIOSxDELIRIUM/mxfp4-silicon-proof.git"`):
> ```bash
> curl -fsSL https://raw.githubusercontent.com/BIOSxDELIRIUM/mxfp4-silicon-proof/main/mxfp4_audit.py | python3 -
> ```

Formal **Lean 4.36.0 pure-kernel** bit-vector specification and machine-checked verification (**41 public theorems** across `Proofs.lean`, `ExtendedProofs.lean`, `Mxfp4Swar32Proof.lean`, `Mlx0325CpuF16BugProof.lean`, and `Mlx0325PatchProof.lean`; `0 sorry`, `0` custom `axiom`, `0 bv_decide`, `0 native_decide`, `warningAsError = true`, zero external dependencies) paired with zero-LUT, zero-branch C99/ARM64 and Apple Metal SWAR decoders and differential conformance testing for **OCP Microscaling (`MX`) v1.0** (`E2M1 × E8M0`) and signed **`FP8-E4M3` `NVFP4`** (`E2M1 × FP8-E4M3`).

**Still present in MLX 0.33.0** (released 18 December 2026). Measured on 22 December 2026 on an Apple M5 Pro: the same 244 of 4,096 `mxfp4` inputs and 1,350 of 65,536 `mxfp8` inputs differ on the CPU FP16 path. A plain GPU call is exact, but `mx.vmap` on the GPU runs the same fallback and shows the same faults. These are edge cases: in the published gpt-oss-20b weights all 597 million scale bytes lie between 115 and 136, where every value is decoded correctly. [Audit report](artifacts/mlx_0330_audit.json)

```python
import mlx.core as mx
w = mx.zeros((1, 4), dtype=mx.uint32)   # 32 mxfp4 values, all zero
s = mx.array([[143]], dtype=mx.uint8)   # scale 2**(143-127) = 65536
for stream in (mx.cpu, mx.gpu):
    print(mx.dequantize(w, s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float16, stream=stream)[0, :4].tolist())
# CPU: [nan, nan, nan, nan]
# GPU: [0.0, 0.0, 0.0, 0.0]
```

**MLX 0.32.5 on Apple M5 Pro.** CPU FP16 dequantization differs from exact rounding on 244 of 4,080 finite-scale inputs. Computing the product in FP32 and then casting to FP16 matches all 4,096 inputs, including signed zero and the NaN scale. [Interactive fault map](artifacts/mlx_0325_red_wall.html) · [Lean 4.36 proof](pure_kernel_lean436/Mlx0325CpuF16BugProof.lean) · [M5 measurements and kernel receipts](artifacts/mlx_0325_verification.md)

**The float32 patch, measured.** A change of 6 added and 4 removed lines in the `fp_dequantize` CPU fallback of MLX v0.32.5 was built from source and measured on the same machine: CPU FP16 mismatches go from 244 to 0 of 4,096 for `mxfp4` and from 1,350 to 0 of 65,536 for `mxfp8`, and no other cell of the measured matrix changes. The fallback also runs under `mx.vmap` on the GPU stream, where the same 244 `mxfp4` mismatches go to 0. The same cast makes `nvfp4` with a global scale return the requested dtype on the CPU. The 16 GPU FP32 mismatches are a separate Metal flush-to-zero effect and remain. [Patch](pr_patches/mlx_0325_mxfp4_cpu_fp32_promotion.patch) · [Lean 4.36 patch proof](pure_kernel_lean436/Mlx0325PatchProof.lean) · [Patch measurements and kernel receipts](artifacts/mlx_0325_patch_verification.md)

---

## 1. Scope, Threat Model & Trust Boundary

Sub-byte microscaling binary formats (`MXFP4`, `NVFP4`) are used across compressed numerical storage, compiler backends, hardware accelerators, and quantized tensor runtimes. Ad-hoc bit-unpackers routinely fail on edge-case IEEE-754 Binary16 / OCP MX v1.0 rules—inflating subnormal `E2M1 = 0b0001` (`0.5`) by `2x`, flushing Binary16 denormals, turning reserved `NaN` scale bytes (`E8M0 = 0xFF`, `FP8-E4M3 ∈ {0x7F, 0xFF}`) into finite values or `±Inf`, or leaking cross-lane arithmetic carries in packed registers.

- **Security & Integrity Threat Model (`untrusted binary block -> validator -> checked decoder`):**
  1. **Silent Finite-Value Corruption:** When a decoder maps `E8M0 = 0xFF` to finite `±2^127` (`~1.7014e38`) or maps invalid `UE4M3` byte `0xFF` to phantom finite `+480.0` (exceeding max OCP E4M3 `448.0`) or flushes `0x7F` to `+0.0`, corrupted binary payloads pass downstream range/NaN checks undetected.
  2. **Boundary Separation & Artifact Policy:** Format loaders/validators must reject prohibited out-of-format scale/padding encodings (e.g., `UE4M3 >= 0x7F` or `E8M0 = 0xFF` in validated model payloads), while direct element decoders (`to_float` / SWAR primitives) map `NaN` scales to canonical quiet `NaN` (`0x7E00` in Binary16—an explicit artifact policy consistent with OCP MX v1.0 §5.1 / §5.4.1) and preserve IEEE-754 `roundTiesToEven` (RNE) and signed zero (`±0.0`) across all 4,096 `(nibble, scale)` states.
  3. **Verification Boundary (Lean `BitVec` vs. C99 / Metal):** Lean 4 proves properties of the algorithmic `BitVec` specifications (`Mxfp4Spec.lean`, `Mxfp4Swar32Proof.lean`) rather than performing C99/Metal compiler translation validation. In `verify_all.py`, `include/mxfp4_swar_ggml.h` is compiled and tested directly in C99 across all `4,096` scalar states per format and `131,072` mixed-lane packed 4-lane blocks, while the ARM64 disassembly and Metal GPU sweeps compile the embedded C99/Metal kernels in `mxfp4_swar_metal.py` (`metal/mxfp4_swar_ggml.metal` hosts standalone `MXFP4` Metal examples).
  4. **Signed `FP8-E4M3` vs. `ggml` Unsigned `UE4M3`:** `nvfp4ToFp16` (`Mxfp4Spec.lean`) and `nvfp4_swar_unpack4` (`include/mxfp4_swar_ggml.h`) model **signed `FP8-E4M3`** (`0xFE -> 0xE940 = -2688.0`), whereas `ggml`'s `block_nvfp4` uses unsigned **`UE4M3`** (`bit 7 = 0`, `0x7F = NaN`, `>= 0x80` invalid high bit). See [METAL_LLAMACPP_BRIDGE_SPEC.md](METAL_LLAMACPP_BRIDGE_SPEC.md) for the `UE4M3` validation boundary.
  5. **32-Bit Formal Circuit vs. Pre-Scaled FP32 GEMV Path:** `Mxfp4Swar32Proof.lean` verifies the full Binary16 RNE `BitVec 32` decoder `mxfp4Swar32Unpack2`, which is distinct from the timed Metal `swar32` GEMV/GEMM kernels (`scripts/bench_fused_gemv_swar_vs_lut_metal.py`). Those GEMV/GEMM kernels decode unscaled `2^-13 * E2M1` pairs (`swar32_decode_pair_2m13`, checked exhaustively across `256` byte pairs in Python, not in Lean), accumulate in FP32, and rescale as `((blk.x + blk.y) * 8192.0f) * sc`. On subnormal/overflow scales, the FP32 GEMV path retains FP32 precision (e.g., `2^-25` for `(0b0001, scale = 103)` instead of Binary16 `+0.0` `0x0000` in Lean / 64-bit Metal SWAR).
- **Empirical Differential Case Studies:** Applying the specification as a differential oracle against shipping open-source runtimes uncovered three specification / malformed-input violations (`Apple MLX 0.32.4` `E8M0 = 0xFF -> ±Inf`, `llama.cpp b12631` `MXFP4 0xFF -> finite ±2^127`, and `llama.cpp b12631` malformed unsigned `UE4M3` `NVFP4 0x7F -> +0.0 / 0xFF -> +480.0`), with isolated edge-case models formalized as pure-kernel witnesses in `Mxfp4Swar32Proof.lean`. **Status on 22 December 2026:** MLX 0.33.0 decodes `E8M0 = 0xFF` to NaN on CPU and GPU, so the first one is fixed. In `llama.cpp` the row validator rejects `0xFF` for `MXFP4`, and validation of `NVFP4` scales is proposed by another contributor in [ggml-org/llama.cpp#33290](https://github.com/ggml-org/llama.cpp/pull/33290). These concern malformed input, not valid models.

---

## 2. Explicit Trusted Computing Base (TCB) & `#print axioms` Disclosure

This repository enforces **`0 sorry`**, **`0` custom `axiom` declarations**, **`0 bv_decide`**, and **`0 native_decide`** under **Lean `v4.36.0`** (`warningAsError = true`, zero external dependencies). All **41 public theorems** (the 24 SWAR/format theorems across `Proofs.lean`, `ExtendedProofs.lean`, and `Mxfp4Swar32Proof.lean` plus 17 MLX 0.32.5 bug and patch theorems across `Mlx0325CpuF16BugProof.lean` and `Mlx0325PatchProof.lean`) are discharged exclusively inside Lean's foundational kernel, with `#print axioms` strictly within `[propext, Classical.choice, Quot.sound]` (zero `_native.bv_decide.ax_*`, zero `Lean.ofReduceBool`, zero `Lean.trustCompiler`) and independently re-checked by `leanchecker`. (`pure_kernel_lean436/` retains an identical copy for backward-compatible links.)

- **24 Public Pure-Kernel SWAR & Format Theorems (`Proofs.lean` 14, `ExtendedProofs.lean` 5, `Mxfp4Swar32Proof.lean` 5):**
  - **`Proofs.lean` (`14` public declarations — `[propext, Classical.choice, Quot.sound]` or subset):**
    1. `Mxfp4SiliconProofs.mxfp4_swar_lane0_eq`
    2. `Mxfp4SiliconProofs.mxfp4_swar_lane_homomorphism`
    3. `Mxfp4SiliconProofs.mxfp4_swar_unpack4_universal_bit_identity`
    4. `Mxfp4SiliconProofs.nvfp4_swar_lane0_eq`
    5. `Mxfp4SiliconProofs.nvfp4_swar_lane_homomorphism`
    6. `Mxfp4SiliconProofs.nvfp4_swar_unpack4_universal_bit_identity`
    7. `Mxfp4SiliconProofs.mxfp4_swar_zero_cross_lane_interference`
    8. `Mxfp4SiliconProofs.mxfp4_signed_zero_exact`
    9. `Mxfp4SiliconProofs.mxfp4_nan_scale_canonical`
    10. `Mxfp4SiliconProofs.nvfp4_nan_and_max_finite_exact`
    11. `Mxfp4SiliconProofs.mxfp4_subnormal_rne_ties_exact`
    12. `Mxfp4SiliconProofs.bug1_subnormal_e2m1_and_fp16_denormal_clobber`
    13. `Mxfp4SiliconProofs.bug2_e8m0_nan_scale_wraps_to_finite`
    14. `Mxfp4SiliconProofs.bug3_unmasked_swar_cross_lane_carry_flips_sign`
  - **`ExtendedProofs.lean` (`5` public declarations — `[propext, Classical.choice, Quot.sound]`):**
    15. `Mxfp4ExtendedProofs.nvfp4_swar_zero_cross_lane_interference`
    16. `Mxfp4ExtendedProofs.mxfp4_sign_flip_equivariance`
    17. `Mxfp4ExtendedProofs.nvfp4_sign_flip_equivariance`
    18. `Mxfp4ExtendedProofs.mxfp4_positive_magnitude_monotone`
    19. `Mxfp4ExtendedProofs.ggml_split_half_repack_bijection` *(pointwise `BitVec 32 -> BitVec 16` extraction equality, not `Function.Bijective`)*
  - **`Mxfp4Swar32Proof.lean` (`5` public declarations — `[propext, Classical.choice, Quot.sound]`):**
    20. `Mxfp4Swar32Proof.mxfp4_swar32_unpack2_universal_bit_identity`
    21. `Mxfp4Swar32Proof.mxfp4_swar32_zero_cross_lane_interference`
    22. `Mxfp4Swar32Proof.bug_mlx_0_32_4_e8m0_0xff_is_bf16_pos_inf`
    23. `Mxfp4Swar32Proof.bug_llamacpp_b12631_mxfp4_0xff_finite_2pow127` *(isolated model clamps `scale < 2`)*
    24. `Mxfp4Swar32Proof.bug_llamacpp_b12631_nvfp4_0x7f_zero_and_0xff_phantom_480` *(isolated model simplifies `e == 0` subnormals to `0x1800`)*
- **17 Public Pure-Kernel MLX 0.32.5 Bug & Float32-Patch Theorems (`Mlx0325CpuF16BugProof.lean` 8, `Mlx0325PatchProof.lean` 9 — `[propext, Classical.choice, Quot.sound]`):**
  See [pure_kernel_lean436/README.md](pure_kernel_lean436/README.md) for the itemized MLX 0.32.5 theorem list and executable matrix checks.

---

## 3. Mathematical Specification (`Mxfp4Spec.lean`)

All bit-vector conversions implement **IEEE-754-2019 Binary16 `roundTiesToEven` (RNE)** over `BitVec 16` two's-complement exponents and 11-bit significands (cross-checked in Python against `fractions.Fraction`):

1. **`FP4-E2M1` (`BitVec 4`, OCP MX v1.0 Section 5.3.3, `bias = 1`, no Inf/NaN):**
   - Signed zero: `0b0000 -> +0.0` (`0x0000`), `0b1000 -> -0.0` (`0x8000`).
   - Subnormal: `0b0001 -> +0.5`, `0b1001 -> -0.5` (`±1.0 × 2⁻¹`).
   - Normal (`e ∈ {1, 2, 3}`): `(-1)^s × (1 + m/2) × 2^(e - 1)` (`±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0`).
2. **`MXFP4` (`E2M1 × E8M0 -> Binary16`, OCP MX v1.0 Section 5.4.1):**
   - `E8M0 = 0xFF` (`2^NaN`): maps all 16 `E2M1` codes (including `±0.0`) to canonical quiet `NaN` (`0x7E00`).
   - Finite `E8M0 ∈ [0..254]` (`2^(scale - 127)`): exact Binary16 overflow (`±Inf` at `>= 65,520`, equivalent to `unbiasedExp > 15` on `E2M1 × E8M0`), normal encoding (`-14 <= unbiasedExp <= 15`), block-parallel subnormal RNE (`-25 <= unbiasedExp <= -15`, `E8M0 ∈ [100..113]`), and signed-zero underflow (`unbiasedExp <= -26`).
3. **`NVFP4` (`E2M1 × signed FP8-E4M3 -> Binary16`, OFP8 / OCP E4M3 `bias = 7`):**
   - Block-level microscaling prior to optional tensor-level FP32 scale: `FP8-E4M3 ∈ {0x7F, 0xFF}` maps to canonical quiet `NaN` (`0x7E00`), while `0x7E` / `0xFE` remain finite `±448.0` (max block-scaled weight `±2,688.0 = 0x6940 / 0xE940`).

---

## 4. Zero-LUT, Zero-Branch SWAR Architecture & Verification (`verify_all.py`)

Rather than table gathers (`tbl` / shared-memory LUTs) or per-lane shift branches, `mxfp4SwarUnpack4` (4 lanes in `uint64_t`) and `mxfp4Swar32Unpack2` (2 lanes in `uint32_t`) exploit uniform twice-magnitude decomposition across packed lanes with borrow-free per-lane masking (`swarMask16(b) = ((b << 15) - b) | (b << 15)`):

- **Layer 1 (Hygiene & Privacy):** Audits all 6 `.lean` proof modules (`Mxfp4Spec.lean`, `Proofs.lean`, `ExtendedProofs.lean`, `Mxfp4Swar32Proof.lean`, `Mlx0325CpuF16BugProof.lean`, `Mlx0325PatchProof.lean`), `include/mxfp4_swar_ggml.h`, `metal/mxfp4_swar_ggml.metal`, `mxfp4_swar_metal.py`, `verify_all.py`, and `README.md` for zero `sorry` / `bv_decide` / `native_decide` / custom `axiom`, strict import allowlists, `127` Lean `theorem` declarations (`41` public + `86` private helpers), zero `>= 9`-digit runs, zero host user path literals, and zero `__pycache__`.
- **Layer 2 (Lean 4.36.0 Pure-Kernel & Axiom Audit):** Runs `lake build` and independent kernel re-checker `lake env leanchecker` across all 6 `.lean` modules and validates all `41` public `#print axioms` outputs strictly within `[propext, Classical.choice, Quot.sound]` (`0` `bv_decide`, `0` `native_decide`, `0` `Lean.trustCompiler`).
- **Layer 3 (Shipped C99 Header & ARM64 Mach-O Disassembly Audit):** Compiles `include/mxfp4_swar_ggml.h` with `clang -O3 -std=c99 -Wall -Wextra -Werror` and checks all `4,096` `MXFP4` + `4,096` `NVFP4` scalar states, `131,072` mixed-lane packed4 blocks per format, and split-half helpers; audits `/usr/bin/otool -tv` on `mxfp4_swar_metal.py`'s `_mxfp4_swar_unpack4_u64` (`121` instructions, `0` branches, `0` memory loads) and `_nvfp4_swar_unpack4_u64` (`110` instructions, `0` branches, `0` memory loads).
- **Layer 4 (Exhaustive Bit-Parity & Hardware Benchmarks):** Sweeps all `4,096` `MXFP4` + `4,096` `NVFP4` scalar states plus `262,144` packed 4-lane blocks (`1,048,576` lanes) on `mxfp4_swar_metal.py`'s ARM64 CPU and Apple M5 Pro Metal GPU kernels (`0` bit mismatches).
- **Layer 5 (Hostile 1-Bit Mutation Matrix):** Applies `5 / 5` single-bit (`Hamming distance == 1`) mutations to `Mxfp4Spec.lean` after verifying the unmutated baseline passes (`rc == 0`), confirming Lean 4.36.0 pure-kernel `decide` rejects all `5 / 5` with explicit refutations.

### Measured Apple M5 Pro Hardware Summary

- **Fused Metal GEMV / Batched GEMM (`scripts/bench_fused_gemv_swar_vs_lut_metal.py` -> `benchmarks/m5pro_fused_gemv_bench.json`, `fastMathEnabled = false`, 30 serial interleaved iterations across rotated banks, `max_rel < 1e-4` against a binary64 Python scalar reference, matching JSON-serialized FP32/NaN values (modulo signed-zero and NaN-payload collapse in JSON equality, non-gating receipt flags) between `swar32_half2` and `lut_const`):**
  - Batched `B = 8` GEMM (`4096 × 4096 × 8`, 4 banks `34 MB`): `364.17 GWeights/s` vs `351.20 GWeights/s` LUT (`1.037x`).
  - Cold-DRAM GEMV (`4096 × 14336 × 4` banks = `119 MB` >> SLC/L2): `125.48 GWeights/s` (`66.76 GB/s`) vs `127.42 GWeights/s` LUT (`0.985x` parity, zero LUT/TG SRAM).
  - Whole-kernel 32-bit vs 64-bit comparison (`4096 × 4096`): `gemv_mxfp4_swar32` (`81.11 GWeights/s`) runs `4.945x` faster than the 64-bit `ulong` `mul_mv_mxfp4_f32_swar` kernel (`16.40 GWeights/s` in `scripts/bench_swar_vs_lut_metal.py`).
  - Honest ALU-bound limit (`1024 × 2048 × 32` zero-DRAM register loop): `swar32_half2` (`165.57 GWeights/s`) trails `lut_const` (`221.21 GWeights/s`, `0.749x`) and `lut_tg` (`351.59 GWeights/s`, `0.471x`).
- **External Standalone 32-bit `uint32 -> half2` Receipt (`benchmarks/m5pro_swar32_bench.json`, recorded by external `mxfp4-swar` CLI not shipped in this repository, `1,048,576` words × 30 iters):** `172.25 GB/s` (`0.2207 ms` median) vs `144.23 GB/s` (`0.2635 ms`) for constant LUT (`1.194x` speedup, `match: true`).
- **ARM64 CPU (`mxfp4_swar_metal.py` batch C99 SWAR on `1,048,576` packed4 blocks / `4,194,304` weights):** `~0.94–0.99 GWeights/s` (`2.57–2.71 GB/s` cached shared-buffer traffic), documenting constant-time, zero-LUT, enclave/RTL-safe exactness rather than scalar LUT replacement.

---

## 5. Reproducible Verification

```bash
lake build
lake env leanchecker Mxfp4Spec Proofs ExtendedProofs Mxfp4Swar32Proof Mlx0325CpuF16BugProof Mlx0325PatchProof
lake env lean Proofs.lean
lake env lean ExtendedProofs.lean
lake env lean Mxfp4Swar32Proof.lean
lake env lean Mlx0325CpuF16BugProof.lean
lake env lean Mlx0325PatchProof.lean
PYTHONDONTWRITEBYTECODE=1 python3 -B verify_all.py
```

---

## 6. Artifact Provenance & License

- **License:** MIT License ([LICENSE](LICENSE)), Copyright (c) 2026 Ernesto (BIOS Research Lab).
- **Provenance & Scope:** This is an open-source, standalone formal verification and deterministic arithmetic library with zero external agent-framework dependencies. Earlier specification drafting and verification scripts incorporated AI coding assistance; all formal claims are mechanically verified by Lean 4.36.0 (`lake build` / `leanchecker` / `#print axioms`) and deterministic hardware/Python verification suites. Upstream runtime bug fixes for external libraries are maintained separately from this repository.
- **AI use in the MLX 0.33.0 audit:** The run and the note above were made by an AI agent of the lab on 2026-12-22. The five-line script and `mxfp4-audit` reproduce every number.
- **AI use in the MLX 0.32.5 patch work:** The patch, its two tests, `pr_patches/verify_mlx_fp_dequantize.py`, `pr_patches/bench_cpu_dequantize.py`, `pure_kernel_lean436/Mlx0325PatchProof.lean`, `pure_kernel_lean436/CheckMlx0325Patch.lean` and the verification notes dated 2026-12-11 were written by an AI coding assistant (Claude) and checked by the commands in `artifacts/mlx_0325_patch_verification.md`. The commit carries a `Co-Authored-By` trailer.
