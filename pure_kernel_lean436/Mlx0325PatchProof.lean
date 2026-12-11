import Mlx0325CpuF16BugProof

/-!
The float32 patch for the MLX v0.32.5 `fp_dequantize` CPU fallback, modelled as
the C++ is written. The lookup table keeps the requested output dtype, the E8M0
scale and the product are binary32, and one cast rounds the product.

`f16ToF32` is the type promotion that `multiply` applies to a binary16 operand.
It is defined on raw words and does not use the rounding code of
`Mlx0325CpuF16BugProof`. `CheckMlx0325Patch.lean` checks its sign and exact
magnitude on all 65,536 words.

`gpuF32` is a model of the measured Metal float32 output. It is not derived from
the Metal source. `CheckMlx0325Patch.lean` compares it with the device words.

The mxfp8 definitions have no kernel theorem over their 65,536 states. The same
executable check compares them with the device words and with the oracle.
-/

namespace Mlx0325
open Mxfp4SiliconProof

/-- Exact IEEE binary16 to binary32 widening. Every NaN becomes the canonical quiet NaN. -/
def f16ToF32 (w : BitVec 16) : BitVec 32 :=
  let x := w.toNat
  let sign := (x >>> 15) <<< 31
  let exp := (x >>> 10) % 32
  let frac := x % 1024
  let top := frac.log2
  BitVec.ofNat 32 <|
    if exp == 31 then (if frac == 0 then sign + 0x7f800000 else 0x7fc00000)
    else if exp == 0 then
      (if frac == 0 then sign
       else sign + ((top + 103) <<< 23) + ((frac - (1 <<< top)) <<< (23 - top)))
    else sign + ((exp + 112) <<< 23) + (frac <<< 13)

/-- The patched CPU fallback for a float16 output. -/
def patchedF16 (n : BitVec 4) (s : BitVec 8) : BitVec 16 :=
  f32ToF16 (f32Mul (f16ToF32 (e2m1ToF16 n)) (e8m0ToF32 s))

/-- The correctly rounded binary32 product. It is exact below 2^128 and infinite from there. -/
def refF32 (n : BitVec 4) (s : BitVec 8) : BitVec 32 :=
  f32Mul (e2m1ToF32 n) (e8m0ToF32 s)

/-- Measured Metal float32 output: a subnormal scale or a subnormal product gives a signed zero. -/
def gpuF32 (n : BitVec 4) (s : BitVec 8) : BitVec 32 :=
  let ref := refF32 n s
  let mag := ref &&& 0x7fffffff
  if (e8m0ToF32 s).toNat < 0x00800000 || mag.toNat < 0x00800000 then ref - mag else ref

/-- The inputs where the Metal float32 output differs from the reference. -/
def expectedGpuFault (n : BitVec 4) (s : BitVec 8) : Bool :=
  (s == 0 && n.toNat % 8 != 0) || (s == 1 && n.toNat % 8 == 1)

/-- OCP FP8 E4M3 as an exact binary32 word. Bytes 0x7f and 0xff are NaN. -/
def e4m3ToF32 (b : BitVec 8) : BitVec 32 :=
  let x := b.toNat
  let sign := (x >>> 7) <<< 31
  let exp := (x >>> 3) % 16
  let man := x % 8
  let top := man.log2
  BitVec.ofNat 32 <|
    if exp == 15 && man == 7 then 0x7fc00000
    else if exp == 0 then
      (if man == 0 then sign
       else sign + ((top + 118) <<< 23) + ((man - (1 <<< top)) <<< (23 - top)))
    else sign + ((exp + 120) <<< 23) + (man <<< 20)

/-- The shipped CPU fallback for mxfp8 with a float16 output. -/
def mxfp8CpuF16 (e s : BitVec 8) : BitVec 16 :=
  f16Mul (f32ToF16 (e4m3ToF32 e)) (f32ToF16 (e8m0ToF32 s))

/-- The patched CPU fallback for mxfp8 with a float16 output. -/
def mxfp8PatchedF16 (e s : BitVec 8) : BitVec 16 :=
  f32ToF16 (f32Mul (f16ToF32 (f32ToF16 (e4m3ToF32 e))) (e8m0ToF32 s))

set_option maxRecDepth 65536
set_option maxHeartbeats 8000000

/-- The E8M0 scale is a binary16 value exactly for scale bytes 103 to 142, and 255 stays NaN. -/
theorem e8m0_scale_fits_fp16 : ∀ s : BitVec 8,
    (f16ToF32 (f32ToF16 (e8m0ToF32 s)) == e8m0ToF32 s) =
      (103 ≤ s.toNat && s.toNat ≤ 142 || s == 255) := by decide

/-- Every E4M3 element is a binary16 value, so its promotion to binary32 is exact. -/
theorem e4m3_fits_fp16 : ∀ e : BitVec 8,
    f16ToF32 (f32ToF16 (e4m3ToF32 e)) = e4m3ToF32 e := by decide

/-- Promotion of each binary16 table entry gives the binary32 table entry. -/
theorem lut_widening_exact : ∀ n : BitVec 4, f16ToF32 (e2m1ToF16 n) = e2m1ToF32 n := by decide

/-- The patch as written equals the float32 pipeline of `Mlx0325CpuF16BugProof`. -/
theorem patched_eq_promoted (n : BitVec 4) (s : BitVec 8) :
    patchedF16 n s = promotedF16 n s := by
  simp only [patchedF16, promotedF16, lut_widening_exact]

/-- The patched fallback equals the reference word for every nibble and scale byte. -/
theorem patched_fp16_exact (n : BitVec 4) (s : BitVec 8) :
    patchedF16 n s = mxfp4ToFp16 n s := by
  rw [patched_eq_promoted]
  exact wide_fp32_fix_exact n s

/-- Each of the 244 inputs where the shipped fallback is wrong is correct after the patch. -/
theorem patch_repairs_every_cpu_fault :
    countStates 255 (fun n s =>
      cpuF16 n s != mxfp4ToFp16 n s && patchedF16 n s == mxfp4ToFp16 n s) = 244 ∧
    countStates 256 (fun n s => patchedF16 n s != mxfp4ToFp16 n s) = 0 := by
  simp only [patched_fp16_exact, beq_self_eq_true, Bool.and_true, bne_self_eq_false]
  exact ⟨finite_fault_counts.2.2.2, by decide⟩

/-- The Metal float32 model differs from the reference exactly at scale 0 and at scale 1 with ±0.5. -/
theorem gpu_fault_partition : ∀ (n : BitVec 4) (s : BitVec 8),
    (gpuF32 n s != refF32 n s) = expectedGpuFault n s := by decide

/-- Sixteen inputs differ. Eight of them have a subnormal reference and eight a normal one. -/
theorem gpu_fault_counts :
    countStates 255 (fun n s => gpuF32 n s != refF32 n s) = 16 ∧
    countStates 255 (fun n s =>
      gpuF32 n s != refF32 n s && (refF32 n s &&& 0x7fffffff).toNat < 0x00800000) = 8 := by
  simp only [gpu_fault_partition]
  decide

/-- The flushed values are below the float16 range. A float16 cast hides all 16 faults. -/
theorem gpu_flush_invisible_in_fp16 : ∀ (n : BitVec 4) (s : BitVec 8),
    f32ToF16 (gpuF32 n s) = mxfp4ToFp16 n s := by decide

#print axioms e8m0_scale_fits_fp16
#print axioms e4m3_fits_fp16
#print axioms lut_widening_exact
#print axioms patched_eq_promoted
#print axioms patched_fp16_exact
#print axioms patch_repairs_every_cpu_fault
#print axioms gpu_fault_partition
#print axioms gpu_fault_counts
#print axioms gpu_flush_invisible_in_fp16

end Mlx0325
