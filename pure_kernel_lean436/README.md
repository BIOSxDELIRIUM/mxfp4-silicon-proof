# Pure-Kernel Lean 4.36.0 Proofs (Zero `bv_decide` / Zero SAT Reflection)

This self-contained Lake package verifies 41 public theorems in Lean 4.36.0. The original three proof modules cover 24 SWAR and format theorems. Eight theorems in `Mlx0325CpuF16BugProof.lean` cover the MLX 0.32.5 CPU FP16 path and its FP32-promoted equivalent to the reference. Nine theorems in `Mlx0325PatchProof.lean` cover the float32 patch as the C++ is written and the 16 Metal float32 inputs that flush to zero.

- **Toolchain:** `leanprover/lean4:v4.36.0` (zero external dependencies)
- All 41 public theorems use only `propext`, `Classical.choice` and `Quot.sound` or a subset.
- **Strictness:** `warningAsError = true`, `autoImplicit = false`, `relaxedAutoImplicit = false`, `0` `sorry`, `0` `native_decide`, `0` custom axioms
- **Proof structure:** algebraic `packFp16x4` / `packFp16x2` lane homomorphisms reducing 64-bit / 32-bit SWAR bit-identity theorems to finite per-lane `Fin` kernel reduction (`decide`)

The repository root continues to keep the original Lean 4.33.1 `bv_decide` suite and `verify_all.py` hardware + mutation harness untouched.

## Build & Verify

```sh
cd pure_kernel_lean436
lake build
```

## MLX 0.32.5

`Mlx0325.cpu_fault_partition` identifies the exact inputs producing each CPU fault. `Mlx0325.finite_fault_counts` counts 224 signed zeros mapped to NaN, two early overflows and 18 subnormal outputs rounded to signed zero. `Mlx0325.wide_fp32_fix_exact` proves bit equality with `mxfp4ToFp16` for every scale byte and nibble.

The executable matrix check compares both coordinates and all five raw-word columns with the model. The verification receipt includes the commands for replaying the proofs and the M5 measurement. [Measurement and verification receipt](../artifacts/mlx_0325_verification.md)

```sh
lake env leanchecker-paranoid Mlx0325CpuF16BugProof
lake env lean --run CheckMlx0325Matrix.lean ../artifacts/mlx_0325_4096_matrix.json
```

## MLX 0.32.5 float32 patch

`Mlx0325.patched_fp16_exact` proves that the patched CPU fallback returns the `mxfp4ToFp16` word for every scale byte and nibble. The model keeps the lookup table in binary16, promotes it to binary32, multiplies by the binary32 scale and rounds once. `Mlx0325.patch_repairs_every_cpu_fault` counts the 244 inputs where the shipped fallback is wrong and the patched one is right. `Mlx0325.e8m0_scale_fits_fp16` states the cause: among the finite E8M0 scales only bytes 103 to 142 are binary16 values.

`Mlx0325.gpu_fault_partition` and `Mlx0325.gpu_fault_counts` describe the 16 inputs where the measured Metal float32 output is a signed zero. `Mlx0325.gpu_flush_invisible_in_fp16` proves that a float16 cast of that output equals the reference on all 4,096 inputs. `gpuF32` is a model of the device measurement and is not derived from the Metal source.

The mxfp8 models have no kernel theorem over their 65,536 states. The executable check compares them with the device and with the Python oracle through a 61-bit fingerprint of all 65,536 float16 words: the oracle, the patched CPU and the GPU equal the patched model, and the stock CPU equals the shipped model. The shipped model and the shipped build are wrong on the same 1,350 states with the same words. The check also compares all eight mxfp4 columns of both builds with the model, checks the sign and exact magnitude of `f16ToF32` on all 65,536 words and writes the 260-row fault table. These executable results are evidence and not kernel theorems. [Patch measurement and verification receipt](../artifacts/mlx_0325_patch_verification.md)

```sh
lake env leanchecker-paranoid Mlx0325PatchProof
lake env lean --run CheckMlx0325Patch.lean ../artifacts/mlx_0325_dequantize_stock.json \
  ../artifacts/mlx_0325_dequantize_patched.json ../artifacts/mlx_0325_fault_pairs.tsv
```
