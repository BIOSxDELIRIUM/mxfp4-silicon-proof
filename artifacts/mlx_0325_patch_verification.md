# [П] MLX 0.32.5 float32 patch: verification receipt

Measured on 2026-12-11 on an Apple M5 Pro, arm64, macOS 27.0.1 (26A434), Xcode 27.0 (27A266a), Apple clang 21.0.0, Apple metal 32023.921, cmake 4.5.1, Python 3.12.15, numpy 2.5.5, pytest 9.2.0. Other jobs loaded the machine during the session, so wall times here are not benchmarks. Parent commit `2bf3fa6c10a29238ef864e5297e3777b1f7cbb04`.

Everything below was run by an AI coding assistant (Claude) on the owner's machine. Nothing was pushed or published. Upstream sources were read with `git clone --depth 1` and GET requests only.

| Path, float16 output | Stock, mismatches | Patched, mismatches |
| --- | ---: | ---: |
| mxfp4 CPU, 4,096 states | 244 | 0 |
| mxfp4 through `mx.vmap`, CPU stream and GPU stream, 4,096 states each | 244 and 244 | 0 and 0 |
| mxfp8 CPU, 65,536 states | 1,350 | 0 |
| mxfp4 GPU kernel, 4,096 states | 0 | 0 |
| mxfp8 GPU kernel, 65,536 states | 0 | 0 |

The 16 mxfp4 GPU float32 mismatches are the same before and after. The patch does not touch the Metal kernel.

## Sources

| Source | Identity |
| --- | --- |
| MLX release wheel | `mlx 0.32.5` and `mlx-metal 0.32.5`, cp312, `macosx_26_0_arm64`, `libmlx.dylib` SHA-256 `93e9d411d03d27c45884f2f3a5e8939e2989d09baf8ba8cc47b298976d30e942` as in the earlier receipt |
| Tag `v0.32.5` | `cfc675e9e59cb6ee29a647cf8fe87ef844eff879`, 2026-11-25 |
| `main` | `c22548bf973e23634217f5d3c0be425e8ea2091a`, 2026-12-10, version 0.33.0 |

`fp_dequantize` is identical at the tag (`mlx/ops.cpp` line 5538) and on `main` (line 5612). `CONTRIBUTING.md`, `AGENTS.md`, the pull request template, the bug report template, `.pre-commit-config.yaml` and `.clang-format` are identical at both commits.

## Stock build, measured again

```sh
PYTHONPATH="$MLX_0325_WHEEL" python3.12 -B repro_mlx_0325_mxfp4_bugs.py
python3.12 -B verify_all.py
```

```text
Apple M5 Pro MLX 0.32.5 {'gpu_scale_0': 14, 'gpu_subnormal': 8, 'gpu_normal': 8, 'gpu_scale_1': 2, 'underflow': 18, 'zero_to_nan': 224, 'overflow': 2}
CPU FP16 244/4080 finite, 244/4096 total
GPU FP32 16/4080 finite, 16/4096 total
Promoted FP16 0/4080 finite, 0/4096 total
exit 0
```

The script rewrote `artifacts/mlx_0325_4096_matrix.json` with the same bytes, SHA-256 `adbc5dc54dd11f7e49965853d8529d66cadb7cf7b17cd1a2b7901ef152adcbe1`. `verify_all.py` ended with `"status": "PASS"` and exit 0, before the changes and again after the README change.

## Builds

```sh
git clone --depth 1 --branch v0.32.5 https://github.com/ml-explore/mlx.git
PYPI_RELEASE=1 python setup.py build_ext --inplace      # unpatched
git apply mlx_0325_mxfp4_cpu_fp32_promotion.patch
PYPI_RELEASE=1 python setup.py build_ext --inplace      # patched, incremental
```

The unpatched source build gives the same reproducer output as the wheel and the same matrix bytes. The incremental rebuild compiled `mlx/ops.cpp.o` and nothing else.

| File | Unpatched source build | Patched source build |
| --- | --- | --- |
| `lib/libmlx.dylib` | `9dbb37c5e0ac3e6ef9c25452b1d33ff948ca4567eee62187a9e3dea4bafa8d94` | `204b6edec1d190c6f9c88262e95c64cb738c99606c649b05f9f59e335c8e7d58` |
| `core.cpython-312-darwin.so` | `0420947c2eb718b8260cabd23235e67d34170c0e1b202c09ff49d8474e306e0c` | same |
| `lib/mlx.metallib` | `bb55336d4f9d7b630bffbb16585b5ab8a261174455f25545994ca1cbe7ed1f3d` | same |

The stock-asserting reproducer fails on the patched build, as it must, because the three CPU fault classes are gone:

```text
AssertionError: Counter({'gpu_scale_0': 14, 'gpu_subnormal': 8, 'gpu_normal': 8, 'gpu_scale_1': 2})
exit 1
```

## Exhaustive matrix

```sh
PYTHONPATH="$MLX_0325_WHEEL"   python3.12 -B pr_patches/verify_mlx_fp_dequantize.py --expect stock   --json artifacts/mlx_0325_dequantize_stock.json
PYTHONPATH="$PATCHED/python"   python3.12 -B pr_patches/verify_mlx_fp_dequantize.py --expect patched --json artifacts/mlx_0325_dequantize_patched.json
```

Stock wheel:

```text
mxfp4  cpu float16     244/4096 {'subnormal_to_zero': 18, 'zero_to_nan': 224, 'early_overflow': 2}
mxfp4  cpu bfloat16      0/4096
mxfp4  cpu float32       0/4096
mxfp4  cpu float64       0/4096
mxfp4  gpu float16       0/4096
mxfp4  gpu bfloat16     16/4096 {'subnormal_to_zero': 8, 'normal_to_zero': 8}
mxfp4  gpu float32      16/4096 {'subnormal_to_zero': 8, 'normal_to_zero': 8}
mxfp8  cpu float16    1350/65536 {'subnormal_to_zero': 684, 'zero_to_nan': 224, 'early_overflow': 442}
mxfp8  cpu bfloat16      0/65536
mxfp8  cpu float32       0/65536
mxfp8  cpu float64       0/65536
mxfp8  gpu float16       0/65536
mxfp8  gpu bfloat16    680/65536 {'subnormal_to_zero': 554, 'normal_to_zero': 126}
mxfp8  gpu float32     694/65536 {'subnormal_to_zero': 568, 'normal_to_zero': 126}
nvfp4  cpu float16       0/4096
nvfp4  cpu bfloat16      0/4096
nvfp4  cpu float32       0/4096
nvfp4  cpu float64       0/4096
nvfp4  gpu float16       0/4096
nvfp4  gpu bfloat16      0/4096
nvfp4  gpu float32       0/4096
mxfp4  cpu float16 via vmap   244/4096 {'subnormal_to_zero': 18, 'zero_to_nan': 224, 'early_overflow': 2}
mxfp4  gpu float16 via vmap   244/4096 {'subnormal_to_zero': 18, 'zero_to_nan': 224, 'early_overflow': 2}
quantizer {'mode': 'mxfp8', 'amax': 1e-05, 'scale_bytes': [102], 'cpu_nonzero': 0, 'gpu_nonzero': 127}
quantizer {'mode': 'mxfp8', 'amax': 3e-05, 'scale_bytes': [104], 'cpu_nonzero': 128, 'gpu_nonzero': 128}
quantizer {'mode': 'mxfp4', 'amax': 1.5e-07, 'scale_bytes': [102], 'cpu_nonzero': 0, 'gpu_nonzero': 98}
quantizer {'mode': 'mxfp4', 'amax': 1e-06, 'scale_bytes': [105], 'cpu_nonzero': 123, 'gpu_nonzero': 123}
PASS every CPU cell matches the 'stock' counts
exit 0
```

Patched build, the lines that differ:

```text
mxfp4  cpu float16       0/4096
mxfp8  cpu float16       0/65536
mxfp4  cpu float16 via vmap     0/4096
mxfp4  gpu float16 via vmap     0/4096
quantizer {'mode': 'mxfp8', 'amax': 1e-05, 'scale_bytes': [102], 'cpu_nonzero': 127, 'gpu_nonzero': 127}
quantizer {'mode': 'mxfp4', 'amax': 1.5e-07, 'scale_bytes': [102], 'cpu_nonzero': 98, 'gpu_nonzero': 98}
PASS every CPU cell matches the 'patched' counts
exit 0
```

The unpatched source build of the tag and the unpatched source build of `main` give the stock output line for line. The patched build of `main` gives the patched output line for line. `mx.vmap` raises `[Primitive::vmap] Not implemented for FromFP8.` for mxfp8 and for nvfp4, so only mxfp4 is measured through a transform.

Each run with the other expectation exits 1:

```text
FAIL mxfp4 cpu float16: 244 mismatches, expected 0
FAIL mxfp8 cpu float16: 1350 mismatches, expected 0
FAIL mxfp4 cpu float16 via vmap: 244 mismatches
```

```text
FAIL mxfp4 cpu float16: 0 mismatches, expected 244
FAIL mxfp8 cpu float16: 0 mismatches, expected 1350
FAIL mxfp4 cpu float16 via vmap: 0 mismatches
```

Between the two JSON files the mxfp4 rows differ in one column, `cpu_float16`, at 244 rows. The patched `cpu_float16` column equals `ref_float16` on 4,096 rows and equals the `fix16` column of the earlier matrix. The stock rows agree with the earlier matrix on `ref16`, `cpu16`, `ref32` and `gpu32`. The mxfp8 CPU float16 faults lie at scale bytes 94–102 and 143–254, 121 distinct bytes, none in 103–142.

Each JSON file also holds a polynomial fingerprint, modulo 2^61 − 1 with every NaN counted as `0x7e00`, of all 65,536 mxfp8 float16 words:

| File | Oracle | CPU | GPU |
| --- | --- | --- | --- |
| stock | 2271748887207312391 | 2154907664251803742 | 2271748887207312391 |
| patched | 2271748887207312391 | 2271748887207312391 | 2271748887207312391 |

The quantizer lines come from `mx.quantize` followed by `mx.dequantize(..., dtype=mx.float16)` on a 4 × 32 block drawn uniformly from ±amax after `mx.random.seed(0)`. They count nonzero outputs of 128. A bisection over the block maximum of a one-group input gives the magnitudes where the stock quantizer starts to emit the affected scale bytes: byte 102 or less up to about 1.335e-05 for mxfp8 and 1.788e-07 for mxfp4, byte 143 or more from about 1.468e+07 for mxfp8 and 1.966e+05 for mxfp4.

## nvfp4 with a global scale

For global scales 2688, 1, 0.37 and 1234.5 and dtypes float16, bfloat16 and float32, over all 4,096 states:

| Build | CPU result dtype for a float16 or bfloat16 request | CPU words equal to GPU words |
| --- | --- | --- |
| Unpatched | float32 | yes after a cast to the requested dtype |
| Patched | the requested dtype | yes, 4,096 of 4,096 in all 12 cases |

## Patch hygiene

| Check | Result |
| --- | --- |
| `git apply --check` on `v0.32.5` | pass |
| `git apply --check` and `git apply` on `main` `c22548b` | pass, `ops.cpp` hunk at offset 74 |
| clang-format 21.1.8 `--dry-run --Werror mlx/ops.cpp` | clean |
| ruff 0.16.10 `check` and `format --check python/tests/test_quantized.py` | clean |
| `.github/scripts/check_stream_args.py` | exit 0 |
| `git diff --numstat` | `6 4 mlx/ops.cpp`, `48 0 python/tests/test_quantized.py` |
| The same three checks on the patched `main` tree, with the `check_stream_args.py` of `main`, which differs from the tag's | clean, clean, exit 0 |

## Upstream tests

```sh
python -m pytest -q python/tests/test_quantized.py     # and with DEVICE=cpu
python -m pytest -q python/tests                       # and with DEVICE=cpu
```

At `v0.32.5`:

| Run | Unpatched | Patched |
| --- | --- | --- |
| `test_quantized.py`, default device | 65 passed, 1 skipped, 7186 subtests | 67 passed, 1 skipped, 7186 subtests |
| `test_quantized.py`, `DEVICE=cpu` | 53 passed, 13 skipped, 4771 subtests | 55 passed, 13 skipped, 4771 subtests |
| all of `python/tests`, default device | 1003 passed, 59 skipped | 1005 passed, 59 skipped |
| all of `python/tests`, `DEVICE=cpu` | 177 failed, 971 passed, 88 skipped | 177 failed, 973 passed, 88 skipped |

The sorted lists of failing test and subtest ids under `DEVICE=cpu` are identical for both builds: 3 tests and 174 subtests in `test_conv.py`, `test_fast_sdpa.py` and `test_fft.py`. `torch` was not installed.

On `main` `c22548b`:

| Run | Unpatched | Patched |
| --- | --- | --- |
| all of `python/tests`, default device | 16 failed, 1052 passed, 68 skipped | 16 failed, 1054 passed, 68 skipped |
| all of `python/tests`, `DEVICE=cpu` | 207 failed, 1016 passed, 101 skipped | 207 failed, 1018 passed, 101 skipped |

Both failing sets are identical with and without the patch. The 16 default-device failures of unpatched `main` on this machine are subtests of five tests, and three runs gave the same set:

```text
   6 python/tests/test_fast_gated_delta.py::TestGatedDelta::test_gated_delta_chunk
   2 python/tests/test_quantized.py::TestQuantized::test_gather_qmm_sorted
   3 python/tests/test_quantized.py::TestQuantized::test_gather_qmm_sorted_unaligned_k
   3 python/tests/test_quantized.py::TestQuantized::test_gather_qmm_sorted_unaligned_k_stays_in_bounds
   2 python/tests/test_quantized.py::TestQuantized::test_qmm_fp4_half_loader
```

The two new tests on the unpatched tag build:

```text
E           AssertionError: False is not true
E           AssertionError: mlx.core.float32 != mlx.core.float16
FAILED test_quantized.py::TestQuantized::test_mx_dequantize_float16_all_scales
FAILED test_quantized.py::TestQuantized::test_nvfp4_dequantize_global_scale_dtype
2 failed, 66 deselected
```

On the patched build: `2 passed, 66 deselected`.

## CPU timing of the fallback

```sh
PYTHONPATH="$BUILD/python" python3.12 -B pr_patches/bench_cpu_dequantize.py <label>
```

2048 × 4096 weights from `mx.random.normal`, `stream=mx.cpu`, minimum over 5 alternating processes × 25 runs, in ms, at `v0.32.5`. The load average was about 9. The nvfp4 and float32 cells run the same code on both sides and differ by up to 11%, so that is the noise floor.

| Cell | Unpatched | Patched |
| --- | ---: | ---: |
| mxfp4 float16 | 48.6 | 47.9 |
| mxfp4 bfloat16 | 51.2 | 48.1 |
| mxfp4 float32 | 44.4 | 48.8 |
| mxfp8 float16 | 1.5 | 3.0 |
| mxfp8 bfloat16 | 7.6 | 5.5 |
| mxfp8 float32 | 1.9 | 2.1 |
| nvfp4 float16 | 45.8 | 48.6 |
| nvfp4 bfloat16 | 49.6 | 53.1 |
| nvfp4 float32 | 45.9 | 46.4 |

An earlier run under a load average near 30 gave the same picture: mxfp8 float16 1.8 to 3.7, mxfp8 bfloat16 9.1 to 5.7.

## Kernel replay

Lean 4.36.0, commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`. The checker binaries have the SHA-256 values of the earlier receipt. Run on a copy of the working tree with an empty `.lake`.

```sh
set -o pipefail
cd pure_kernel_lean436
lake build
lake env leanchecker-paranoid Mlx0325PatchProof
lake env leanexport Mlx0325PatchProof -- \
  Mlx0325.typed_scale_bits Mlx0325.subnormal_underflows Mlx0325.zero_becomes_nan \
  Mlx0325.half_overflows_at_143 Mlx0325.cpu_fault_partition Mlx0325.finite_fault_counts \
  Mlx0325.wide_fp32_fix_exact Mlx0325.wide_fp32_fix_counts \
  Mlx0325.e8m0_scale_fits_fp16 Mlx0325.e4m3_fits_fp16 Mlx0325.lut_widening_exact \
  Mlx0325.patched_eq_promoted Mlx0325.patched_fp16_exact Mlx0325.patch_repairs_every_cpu_fault \
  Mlx0325.gpu_fault_partition Mlx0325.gpu_fault_counts Mlx0325.gpu_flush_invisible_in_fp16 \
  | tee .lake/mlx0325-patch-export.ndjson | nanoda_bin nanoda-mlx0325.json
lake env lean --run CheckMlx0325Matrix.lean ../artifacts/mlx_0325_4096_matrix.json
lake env lean --run CheckMlx0325Patch.lean ../artifacts/mlx_0325_dequantize_stock.json \
  ../artifacts/mlx_0325_dequantize_patched.json ../artifacts/mlx_0325_fault_pairs.tsv
```

| Check | Exit | Observed result |
| --- | ---: | --- |
| Clean build of HEAD `2bf3fa6` before any change | 0 | 16 jobs, 32 axiom reports, then paranoid replay, Rust replay of 2,571 declarations and the matrix check, all exit 0 |
| Clean build of the working tree | 0 | 19 jobs, warnings treated as errors, 41 axiom reports, all within `propext`, `Classical.choice`, `Quot.sound` |
| leanchecker-paranoid on `Mlx0325PatchProof` | 0 | silent |
| leanexport / tee / nanoda_bin | 0 / 0 / 0 | 148,621 exported records, 2,595 declarations checked, no errors, the three axioms above and no other |
| `CheckMlx0325Matrix.lean` | 0 | `4096/4096 coordinate pairs and all five raw-word columns agree.` |
| `CheckMlx0325Patch.lean` | 0 | output below |

```text
info: Mlx0325PatchProof.lean:127:0: 'Mlx0325.e8m0_scale_fits_fp16' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325PatchProof.lean:128:0: 'Mlx0325.e4m3_fits_fp16' depends on axioms: [propext, Quot.sound]
info: Mlx0325PatchProof.lean:129:0: 'Mlx0325.lut_widening_exact' depends on axioms: [propext, Quot.sound]
info: Mlx0325PatchProof.lean:130:0: 'Mlx0325.patched_eq_promoted' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325PatchProof.lean:131:0: 'Mlx0325.patched_fp16_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325PatchProof.lean:132:0: 'Mlx0325.patch_repairs_every_cpu_fault' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325PatchProof.lean:133:0: 'Mlx0325.gpu_fault_partition' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325PatchProof.lean:134:0: 'Mlx0325.gpu_fault_counts' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325PatchProof.lean:135:0: 'Mlx0325.gpu_flush_invisible_in_fp16' depends on axioms: [propext, Classical.choice, Quot.sound]
```

```text
mxfp4: 4096/4096 rows and all eight columns agree for the stock and the patched build.
mxfp4: 244 CPU float16 faults in the stock build, 0 in the patched build, 16 GPU float32 faults in both.
mxfp8: 65536-word fingerprints of the oracle, the stock CPU, the patched CPU and both GPU runs equal the model.
mxfp8: the model and the stock build agree on all 1350 CPU float16 faults, 0 in the patched build.
f16ToF32: 65536/65536 words widen with the same sign and the exact magnitude, NaN to 0x7fc00000.
Wrote 260 fault rows to ../artifacts/mlx_0325_fault_pairs.tsv.
```

The two mxfp8 lines and the `f16ToF32` line come from the executable check. They are not kernel theorems, and a fingerprint match is evidence, not proof. A kernel `decide` over all 65,536 binary16 words was tried for a widening round trip. It passed with `decide +kernel` in about four minutes and was left out of the package for that cost.

**Negative controls.** Each changed one input and was rejected with exit 1.

```text
patched word (143, 8) set to 0x7e00:
uncaught exception: patched scale 143, nibble 8, cpu_float16: measured 32256, model 32768
one measured mxfp8 fault removed:
uncaught exception: scale 143, element 16: model 26624 31744, measured #[143, 17, 26752, 31744]
stock GPU word (1, 9) set to the unflushed subnormal:
uncaught exception: stock scale 1, nibble 9, gpu_float32: measured 2151677952, model 2147483648
patched mxfp8 CPU fingerprint changed by one:
uncaught exception: patched mxfp8 float16 fingerprint cpu: measured 2271748887207312392, model 2271748887207312391
Classical.choice removed from the allowlist:
Error: export file declares unpermitted axiom "Classical.choice"
```

## Independent review

A second AI agent with no access to these conclusions reviewed the patch, the tool, the Lean files and the documents against the tag checkout, the logs and the saved policy pages. It reported no blocker. Its findings led to these changes: the `mx.vmap` path was measured and documented, the mxfp8 bridge was extended from the 1,350 fault states to all 65,536 states, the widening check was changed from a round trip to an exactness check, the quantizer table was made reproducible, the last page of one GitHub search was fetched, and the benchmark script was added. The reviewer is the same model family as the author, so this is not a cross-family review.

## Not measured

The CUDA backend, any Linux or x86 build and any Apple chip other than the M5 Pro. The C++ tests under `tests/` were not built. Lean does not verify the C++ source, `std::pow` or the compiler. It models IEEE arithmetic on raw words, and the executable checks tie that model to the measured words.

## SHA-256

```text
e9fdc5afd0edad5fc3477d11583c803965e7cb09a445aa55802036bf0ed0bd15  pr_patches/mlx_0325_mxfp4_cpu_fp32_promotion.patch
5508c4a8ad589e74159a3f48038dcb3430d33ee26d6837aa06dfde4dc075729b  pr_patches/verify_mlx_fp_dequantize.py
6b06e4cfe35384b669084789c0fe47b7a6f33f4ae1e5a5370f6c9544e82cf843  pr_patches/bench_cpu_dequantize.py
fa45b63d0c3f2abea4ff7a05ca8fd3bb67d3bd8ec3e9b95344d3d8b3d7cc4fda  artifacts/mlx_0325_dequantize_stock.json
a4d56ae7ab719999c64de7bead579170265656827ae1ca2466d5c577b6cd34cd  artifacts/mlx_0325_dequantize_patched.json
493173ee10734acdf9a4f81cdcbbff6c53c91d3cbd8cba1d339fcdb2f29f36ae  artifacts/mlx_0325_fault_pairs.tsv
adbc5dc54dd11f7e49965853d8529d66cadb7cf7b17cd1a2b7901ef152adcbe1  artifacts/mlx_0325_4096_matrix.json
642dfbcbdb737800675f9e6ec2e8a308186017eff80fa6f9d1ca9028c3040f92  pure_kernel_lean436/Mlx0325PatchProof.lean
3bca1637e60c94540a67b7f15f654e0333c3ae7ed784cd134cf3ffa76059f1d9  pure_kernel_lean436/CheckMlx0325Patch.lean
0679d22b9cd5c8cb80b30a6d34f584efff4c42360e63faa26f0cdab43c77a789  pure_kernel_lean436/Mlx0325CpuF16BugProof.lean
88a19d05b9b3a148d2805585bc92a469758f9db10888ce256341b7aa2efab29a  pure_kernel_lean436/lakefile.toml
46b9b689994b4e8b4b152f6ec666ef86e05828275d54d96fc061b0d8d870acd4  pure_kernel_lean436/.lake/build/lib/lean/Mlx0325PatchProof.olean
9b5e1522d1e21d200fa68c8e221101e674d4b62004a1b08a8804351741119ae0  pure_kernel_lean436/.lake/mlx0325-patch-export.ndjson
204b6edec1d190c6f9c88262e95c64cb738c99606c649b05f9f59e335c8e7d58  libmlx.dylib (v0.32.5 + patch, source build)
9dbb37c5e0ac3e6ef9c25452b1d33ff948ca4567eee62187a9e3dea4bafa8d94  libmlx.dylib (v0.32.5, source build)
1b53ba745f589baa29ddf3ee4ce23c5643bb9d10b80e673e811cb649029585f6  mlx/ops.cpp at v0.32.5
e6cd6f4e01bb307adf841169d92ba028f4ce831980fcfa75de56fab12822fc92  CONTRIBUTING.md at v0.32.5 and main c22548b
5639bca30e983f0f25f7e65559152dd6ab65140155b78b21aa3b83c43ded31c7  AGENTS.md at v0.32.5 and main c22548b
35e5c4d2916c3303d99801393f85829caab75f8fc07a2726e18a9faf4b6d6885  .github/pull_request_template.md at v0.32.5 and main c22548b
b17ce862cb5e305e59a37fa8dbec722ef62b40a464f621c193d1e478c6c0a962  .github/ISSUE_TEMPLATE/bug_report.md at v0.32.5 and main c22548b
```
