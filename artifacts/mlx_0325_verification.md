# [П] MLX 0.32.5 MXFP4 verification receipt

Measured on 2026-12-10 on an Apple M5 Pro, arm64, macOS 27.0.1 (26A434), GPU architecture `applegpu_g17s`, Python 3.12.15. The device measurements compare IEEE words, including the signs of zero and the quiet NaN encodings. The rollback tag `rollback/pre-mlx0325-proof-20261210` identifies the parent commit `d9be401e58ed90f2d9b885904a701e1eb758c397`.

| Measured path | Finite-scale mismatches / 4,080 | NaN-scale mismatches / 16 | Total mismatches / 4,096 |
| --- | ---: | ---: | ---: |
| CPU FP16 | 244 | 0 | 244 |
| GPU FP32 | 16 | 0 | 16 |
| CPU FP32 decode followed by CPU FP16 cast | 0 | 0 | 0 |

## Device measurement

Run from the project root. The interpreter loads the digest's installed MLX binary directly. On another Apple Silicon machine with MLX 0.32.5 installed, the same script runs with that installation's Python.

```sh
PYTHONPATH="<path-to-mlx-0.32.5>" \
  /opt/homebrew/bin/python3.12 -B repro_mlx_0325_mxfp4_bugs.py
```

```text
Apple M5 Pro MLX 0.32.5 {'gpu_scale_0': 14, 'gpu_subnormal': 8, 'gpu_normal': 8, 'gpu_scale_1': 2, 'underflow': 18, 'zero_to_nan': 224, 'overflow': 2}
CPU FP16 244/4080 finite, 244/4096 total
GPU FP32 16/4080 finite, 16/4096 total
Promoted FP16 0/4080 finite, 0/4096 total
exit 0
```

Each group of 32 contains two copies of the 16 nibbles. The reproducer checks the copies for bit equality. The independent Python oracle uses exact Fractions and searches ordered positive IEEE words. At ties it selects the even word, including at the transition to infinity. Each cell stores the signed exact OCP value, both reference formats and all three measured outputs. Row index is `16 * scale + nibble`. A second check using Python's binary16 and binary32 `struct.pack` on the exactly binary64-representable finite input dyadics matched both references on all 4,096 rows. [Reproducer](../repro_mlx_0325_mxfp4_bugs.py) · [Raw matrix](mlx_0325_4096_matrix.json)

| CPU FP16 input | Count | Reference → observed |
| --- | ---: | --- |
| Scale 143–254, nibble 0 or 8 | 224 | `0x0000` or `0x8000` → `0x7e00`. The scale itself rounds to `0x7c00`. |
| Scale 143, nibble 1 or 9 | 2 | `0x7800` → `0x7c00` and `0xf800` → `0xfc00` (±32,768 → ±∞). |
| Scale 100, 101 or 102 | 18 | Respectively 2, 6 and 10 signed subnormal outputs become signed zero. For example, scale 100 and nibble 7 gives `0x0001` → `0x0000`. |

At GPU scale 0 the scale itself is subnormal. All 14 nonzero nibbles yield signed zero, including eight whose correctly rounded FP32 products are normal. At scale 1 only nibbles 1 and 9 flush. Across both scales eight expected products are subnormal and eight are normal. At the reserved scale 255 all 16 nibbles produce `0x7e00` on the two FP16 paths and `0x7fc00000` on the FP32 path.

The tagged MLX CPU fallback computes the scale in the requested output dtype and uses that scale in its multiply. The formal model uses raw IEEE words for the scale cast and products. The theorem `typed_scale_bits` relates the cast to direct FP16 rounding of the power of two. The promoted device run requests FP32 from the shipping CPU decoder and then calls `astype(mx.float16)` on that stream. [MLX v0.32.5 CPU fallback at the tagged commit](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/ops.cpp#L5641-L5660) · [Formal model and eight theorems](../pure_kernel_lean436/Mlx0325CpuF16BugProof.lean)

The same `mx.cpu` stream also evaluated the fallback's subtract, power and NaN mask at each dtype. Reading the FP16 scale words before the multiply gave the following output.

```text
256/256 CPU typed scales match FP32-to-FP16 and Fraction RNE.
112 positive infinities, exactly scale bytes 143 through 254.
Scale words: 100=0x0000 101=0x0000 102=0x0000 103=0x0001 142=0x7800 143=0x7c00 254=0x7c00 255=0x7e00
exit 0
```

## Kernel replay

Lean 4.36.0, commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`. Exporter 3.1.0. Rust nanoda_bin 0.4.17. All eight theorem declarations were present in the export. Its axiom declarations are exactly `propext`, `Classical.choice` and `Quot.sound`. The Rust configuration enables the natural-number and string-literal kernel extensions and rejects every unlisted axiom. [Checker configuration](../pure_kernel_lean436/nanoda-mlx0325.json)

Run from the project root in Bash or Zsh.

```sh
set -o pipefail
cd pure_kernel_lean436
toolbin="$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin"
"$toolbin/lake" build
"$toolbin/lake" env leanchecker-paranoid Mlx0325CpuF16BugProof
"$toolbin/lake" env leanexport Mlx0325CpuF16BugProof -- \
  Mlx0325.typed_scale_bits Mlx0325.subnormal_underflows Mlx0325.zero_becomes_nan \
  Mlx0325.half_overflows_at_143 Mlx0325.cpu_fault_partition Mlx0325.finite_fault_counts \
  Mlx0325.wide_fp32_fix_exact Mlx0325.wide_fp32_fix_counts \
  | tee .lake/mlx0325-export.ndjson | "$toolbin/nanoda_bin" nanoda-mlx0325.json
"$toolbin/lake" env lean --run CheckMlx0325Matrix.lean ../artifacts/mlx_0325_4096_matrix.json
```

| Check | Exit | Observed result |
| --- | ---: | --- |
| Lake build in the package | 0 | 16 jobs, warnings treated as errors, eight new theorem axiom reports |
| Lake rebuild from source in an empty project-local build directory | 0 | 16 jobs, zero warnings, byte-identical proof module |
| leanchecker-paranoid | 0 | Replayed the new module in 19.29 s |
| leanexport / tee / nanoda_bin | 0 / 0 / 0 | 147,232 exported records, 2,571 declarations checked, zero errors |
| Executable Lean matrix comparison | 0 | Both coordinates and five raw-word columns agree on every row |

The kernel theorems cover the CPU bug and its promoted FP16 result. The separate executable comparison binds the functions to the measured words and checks the GPU trace against input and output flush-to-zero behavior. The GPU findings are device measurements. [Matrix comparison](../pure_kernel_lean436/CheckMlx0325Matrix.lean)

<details>
<summary>Full clean Lake build and axiom output</summary>

```text
✔ [2/16] Built Mxfp4Spec (1.3s)
ℹ [5/16] Built Mlx0325CpuF16BugProof (20s)
info: Mlx0325CpuF16BugProof.lean:169:0: 'Mlx0325.typed_scale_bits' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325CpuF16BugProof.lean:170:0: 'Mlx0325.zero_becomes_nan' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325CpuF16BugProof.lean:171:0: 'Mlx0325.half_overflows_at_143' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325CpuF16BugProof.lean:172:0: 'Mlx0325.cpu_fault_partition' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325CpuF16BugProof.lean:173:0: 'Mlx0325.subnormal_underflows' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325CpuF16BugProof.lean:174:0: 'Mlx0325.finite_fault_counts' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325CpuF16BugProof.lean:175:0: 'Mlx0325.wide_fp32_fix_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mlx0325CpuF16BugProof.lean:176:0: 'Mlx0325.wide_fp32_fix_counts' depends on axioms: [propext, Classical.choice, Quot.sound]
ℹ [8/16] Built Proofs (30s)
info: Proofs.lean:1253:0: 'Mxfp4SiliconProofs.mxfp4_swar_lane0_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1254:0: 'Mxfp4SiliconProofs.mxfp4_swar_lane_homomorphism' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1255:0: 'Mxfp4SiliconProofs.mxfp4_swar_unpack4_universal_bit_identity' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
info: Proofs.lean:1256:0: 'Mxfp4SiliconProofs.nvfp4_swar_lane0_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1257:0: 'Mxfp4SiliconProofs.nvfp4_swar_lane_homomorphism' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1258:0: 'Mxfp4SiliconProofs.nvfp4_swar_unpack4_universal_bit_identity' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
info: Proofs.lean:1259:0: 'Mxfp4SiliconProofs.mxfp4_signed_zero_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1260:0: 'Mxfp4SiliconProofs.mxfp4_nan_scale_canonical' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1261:0: 'Mxfp4SiliconProofs.nvfp4_nan_and_max_finite_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1262:0: 'Mxfp4SiliconProofs.mxfp4_subnormal_rne_ties_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1263:0: 'Mxfp4SiliconProofs.mxfp4_swar_zero_cross_lane_interference' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1264:0: 'Mxfp4SiliconProofs.bug1_subnormal_e2m1_and_fp16_denormal_clobber' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
info: Proofs.lean:1265:0: 'Mxfp4SiliconProofs.bug2_e8m0_nan_scale_wraps_to_finite' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Proofs.lean:1266:0: 'Mxfp4SiliconProofs.bug3_unmasked_swar_cross_lane_carry_flips_sign' depends on axioms: [propext, Quot.sound]
ℹ [11/16] Built Mxfp4Swar32Proof (14s)
info: Mxfp4Swar32Proof.lean:745:0: 'Mxfp4Swar32Proof.mxfp4_swar32_unpack2_universal_bit_identity' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
info: Mxfp4Swar32Proof.lean:746:0: 'Mxfp4Swar32Proof.mxfp4_swar32_zero_cross_lane_interference' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mxfp4Swar32Proof.lean:747:0: 'Mxfp4Swar32Proof.bug_mlx_0_32_4_e8m0_0xff_is_bf16_pos_inf' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Mxfp4Swar32Proof.lean:748:0: 'Mxfp4Swar32Proof.bug_llamacpp_b12631_mxfp4_0xff_finite_2pow127' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
info: Mxfp4Swar32Proof.lean:749:0: 'Mxfp4Swar32Proof.bug_llamacpp_b12631_nvfp4_0x7f_zero_and_0xff_phantom_480' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
ℹ [14/16] Built ExtendedProofs (14s)
info: ExtendedProofs.lean:171:0: 'Mxfp4ExtendedProofs.nvfp4_swar_zero_cross_lane_interference' depends on axioms: [propext, Classical.choice, Quot.sound]
info: ExtendedProofs.lean:172:0: 'Mxfp4ExtendedProofs.mxfp4_sign_flip_equivariance' depends on axioms: [propext, Classical.choice, Quot.sound]
info: ExtendedProofs.lean:173:0: 'Mxfp4ExtendedProofs.nvfp4_sign_flip_equivariance' depends on axioms: [propext, Classical.choice, Quot.sound]
info: ExtendedProofs.lean:174:0: 'Mxfp4ExtendedProofs.mxfp4_positive_magnitude_monotone' depends on axioms: [propext, Classical.choice, Quot.sound]
info: ExtendedProofs.lean:175:0: 'Mxfp4ExtendedProofs.ggml_split_half_repack_bijection' depends on axioms: [propext, Classical.choice, Quot.sound]
Build completed successfully (16 jobs).
real 47.44
user 144.77
sys 5.00
exit 0
```

</details>

**Paranoid replay** completed silently. The timing wrapper recorded the following output.

```text
real 19.29
user 18.00
sys 0.96
exit 0
```

**Rust replay and exported axioms**

```text
axiom propext {a b : Prop} : Iff a b → Eq a b

axiom Classical.choice.{u} {α : Sort u} : Nonempty α → α

axiom Quot.sound.{u} {α : Sort u} {r : α → α → Prop} {a b : α} : r a b → Eq (Quot.mk r a) (Quot.mk r b)

Checked 2571 declarations with no errors
real 11.55
user 10.38
sys 0.46
leanexport / tee / nanoda exits: 0 0 0
```

**Model-to-measurement comparison**

```text
4096/4096 coordinate pairs and all five raw-word columns agree.
exit 0
```

**Negative controls.** Changing the CPU word for `(143, 8)` to negative zero and removing `Classical.choice` from a copy of the allowlist produced the following independent rejections.

```text
uncaught exception: scale 143, nibble 8, cpu16: matrix 32768, model 32256
matrix checker exit 1

Error: export file declares unpermitted axiom "Classical.choice"

run with `-h` or `--help` for help
nanoda exit 1
```

## Offline visual inspection

The single-file map embeds the measured JSON verbatim. Chromium opened the HTML from disk with networking disabled. The checks exercised all three path selectors, sampled each cell's rendered color, compared each hover readout to the corresponding row, and tested pinning, keyboard movement, zoom, mobile touch and byte-for-byte JSON export. [Offline fault map](mlx_0325_red_wall.html)

```text
desktop 1440x900 WebGL2  /  256 × 16 measured states 156.0.8078.4 12288 pixels, 4096 inspector rows, pin, arrows, zoom and JSON export passed
tablet 1024x768 WebGL2  /  256 × 16 measured states 156.0.8078.4 12288 pixels, 4096 inspector rows, pin, arrows, zoom and JSON export passed
fallback 1440x900 Canvas 2D  /  256 × 16 measured states 156.0.8078.4 12288 pixels, 4096 inspector rows, pin, arrows, zoom and JSON export passed
mobile 390x844 WebGL2  /  256 × 16 measured states 156.0.8078.4 touch and 8x window passed
Page/console errors [] external requests [] warnings []
Embedded + downloaded JSON SHA256 adbc5dc54dd11f7e49965853d8529d66cadb7cf7b17cd1a2b7901ef152adcbe1
exit 0
```

## SHA-256

```text
adbc5dc54dd11f7e49965853d8529d66cadb7cf7b17cd1a2b7901ef152adcbe1  artifacts/mlx_0325_4096_matrix.json
f2e5de3b77b646bf8e798062afddbc364a579381f93c0497e97b1544c27d48cc  artifacts/mlx_0325_red_wall.html
36bd6142929448130500853677e169ef43575403cb8fe32d1f6190542b52c86e  repro_mlx_0325_mxfp4_bugs.py
0679d22b9cd5c8cb80b30a6d34f584efff4c42360e63faa26f0cdab43c77a789  pure_kernel_lean436/Mlx0325CpuF16BugProof.lean
a474c1806c13c0e18aab757d6c98216c07d431a03ba0265752445252960174a1  pure_kernel_lean436/CheckMlx0325Matrix.lean
7c5e54e0ae7e7277b3272831b90525b6f883ea14788c51a032069412b0c69803  pure_kernel_lean436/nanoda-mlx0325.json
7b1591d364f80a56bd6df6a3e7060f11f44b3429b737dbc3fcbec90c136c1bb9  pure_kernel_lean436/.lake/build/lib/lean/Mlx0325CpuF16BugProof.olean
d39966f7f7aabbd1b5709e061a606e7d663138a1470a51942f0d10ddaf1e3b84  pure_kernel_lean436/.lake/mlx0325-export.ndjson
668a0fbbd98996db5b1ef210386baf2304ad37562893625e105810e531b5c481  leanchecker-paranoid
f636fac376b5e32381aa32aa90e4a51e4092176b2a9ad28bc7d7c74d61237897  leanexport
85daddc584afe0d8fa28e18d4c566219bc3c8ddd8b0d43b90285a8f5b35faf2c  nanoda_bin
208b799a697ef191d9c1694f483c09a0bab915a61788a92d8df9d5cc94c16486  core.cpython-312-darwin.so
93e9d411d03d27c45884f2f3a5e8939e2989d09baf8ba8cc47b298976d30e942  libmlx.dylib
2623f038a7d41fac6e5554328d8a10f783727b9738bad254b698cc9854ab9630  mlx.metallib
```
