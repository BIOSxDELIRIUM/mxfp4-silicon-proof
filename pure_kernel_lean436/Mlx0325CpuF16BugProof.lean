import Mxfp4Spec

/-!
MLX v0.32.5, `mlx/ops.cpp`, `fp_dequantize` CPU fallback, group size 32.
The LUT, power of two and multiply all have the requested output dtype.
Rounding the exact E8M0 scale to that dtype models the typed power operation.
The independent reference `mxfp4ToFp16` encodes directly from the input fields.
The two pipelines below pass actual IEEE words between operations, including
binary32 subnormals, intermediate overflow, signed zeros and canonical NaNs.
-/

namespace Mlx0325
open Mxfp4SiliconProof

private structure Format where
  frac : Nat
  bias : Nat

private def half : Format := ⟨10, 15⟩
private def single : Format := ⟨23, 127⟩

private inductive Value where
  | nan
  | inf (negative : Bool)
  | finite (negative : Bool) (coefficient : Nat) (power : Int)

private def Format.infBits (f : Format) : Nat := (2 * f.bias + 1) <<< f.frac
private def Format.signBit (f : Format) : Nat := (2 * f.bias + 2) <<< f.frac

/-- Round the nonnegative dyadic c × 2^shift to the nearest integer, ties to even. -/
private def roundScaled (c : Nat) : Int → Nat
  | .ofNat k => c <<< k
  | .negSucc k =>
    let midpoint := 1 <<< k
    let q := c >>> (k + 1)
    let r := c % (2 * midpoint)
    if r > midpoint || (r == midpoint && q % 2 == 1) then q + 1 else q

private def pack (f : Format) : Value → Nat
  | .nan => f.infBits + (1 <<< (f.frac - 1))
  | .inf neg => neg.toNat * f.signBit + f.infBits
  | .finite neg c e =>
    let sign := neg.toNat * f.signBit
    if c == 0 then sign else
      let top := (c.log2 : Int) + e
      let quantum := max top (1 - (f.bias : Int)) - (f.frac : Int)
      let sig := roundScaled c (e - quantum)
      -- sig includes the leading bit of a normal. Addition carries a rounded
      -- significand into the next binade (also from subnormal to normal).
      let base := ((top + (f.bias : Int)).toNat - 1) <<< f.frac
      sign + min f.infBits (base + sig)

private def unpack (f : Format) (word : Nat) : Value :=
  let neg := decide (f.signBit ≤ word)
  let mag := word % f.signBit
  let exp := mag >>> f.frac
  let frac := mag % (1 <<< f.frac)
  if mag > f.infBits then .nan
  else if mag == f.infBits then .inf neg
  else if exp == 0 then .finite neg frac (1 - (f.bias : Int) - (f.frac : Int))
  else .finite neg ((1 <<< f.frac) + frac) ((exp : Int) - (f.bias : Int) - (f.frac : Int))

private def product : Value → Value → Value
  | .nan, _ | _, .nan => .nan
  | .inf x, .inf y => .inf (xor x y)
  | .finite x c _, .inf y | .inf y, .finite x c _ =>
    if c == 0 then .nan else .inf (xor x y)
  | .finite x a e, .finite y b d => .finite (xor x y) (a * b) (e + d)

private def element (n : BitVec 4) : Value :=
  let m := n.toNat % 8
  -- Twice the magnitudes of E2M1 are 0, 1, 2, 3, 4, 6, 8, 12.
  let c := if m < 4 then m else (2 + m % 2) <<< (m / 2 - 1)
  .finite (decide (8 ≤ n.toNat)) c (-1)

def e8m0ToF32 (s : BitVec 8) : BitVec 32 :=
  if s == 255 then 0x7fc00000 else
  if s == 0 then 0x00400000 else BitVec.ofNat 32 (s.toNat <<< 23)

def e2m1ToF16 (n : BitVec 4) : BitVec 16 := BitVec.ofNat 16 (pack half (element n))
def e2m1ToF32 (n : BitVec 4) : BitVec 32 := BitVec.ofNat 32 (pack single (element n))

def f32ToF16 (w : BitVec 32) : BitVec 16 := BitVec.ofNat 16 (pack half (unpack single w.toNat))

def f16Mul (x y : BitVec 16) : BitVec 16 :=
  BitVec.ofNat 16 (pack half (product (unpack half x.toNat) (unpack half y.toNat)))

def f32Mul (x y : BitVec 32) : BitVec 32 :=
  BitVec.ofNat 32 (pack single (product (unpack single x.toNat) (unpack single y.toNat)))

def cpuF16 (n : BitVec 4) (s : BitVec 8) : BitVec 16 :=
  f16Mul (e2m1ToF16 n) (f32ToF16 (e8m0ToF32 s))

def promotedF16 (n : BitVec 4) (s : BitVec 8) : BitVec 16 :=
  f32ToF16 (f32Mul (e2m1ToF32 n) (e8m0ToF32 s))

inductive Fault where
  | matchBits | zeroToNaN | halfOverflow | underflow | other
  deriving DecidableEq, BEq

/-- Classify the output words. An unexpected difference has its own constructor. -/
def cpuFault (n : BitVec 4) (s : BitVec 8) : Fault :=
  let got := cpuF16 n s
  let want := mxfp4ToFp16 n s
  let mag := want &&& 0x7fff
  let sign := want &&& 0x8000
  if got == want then .matchBits
  else if mag == 0 && got == 0x7e00 then .zeroToNaN
  else if mag == 0x7800 && got == (sign ||| 0x7c00) then .halfOverflow
  else if mag.toNat < 1024 && got == sign then .underflow
  else .other

/-- Disjoint input sets; the two signs use the same magnitude code. -/
def expectedFault (n : BitVec 4) (s : BitVec 8) : Fault :=
  let m := n.toNat % 8
  if 143 ≤ s.toNat && s.toNat ≤ 254 && m == 0 then .zeroToNaN
  else if s == 143 && m == 1 then .halfOverflow
  else if (s == 100 && m == 7) || (s == 101 && 5 ≤ m) || (s == 102 && 3 ≤ m) then .underflow
  else .matchBits

def countStates (scaleCount : Nat) (p : BitVec 4 → BitVec 8 → Bool) : Nat :=
  ((List.range scaleCount).map fun s =>
    (List.range 16).countP fun n => p (BitVec.ofNat 4 n) (BitVec.ofNat 8 s)).sum

set_option maxRecDepth 65536
set_option maxHeartbeats 8000000

/-- The cast model equals direct binary16 RNE of the CPU fallback's typed power of two. -/
theorem typed_scale_bits : ∀ s : BitVec 8, f32ToF16 (e8m0ToF32 s) =
    (if s == 255 then 0x7e00 else
      BitVec.ofNat 16 (pack half (.finite false 1 ((s.toNat : Int) - 127)))) := by decide

theorem zero_becomes_nan : ∀ s : BitVec 8, 143 ≤ s.toNat → s.toNat ≤ 254 →
    f32ToF16 (e8m0ToF32 s) = 0x7c00 ∧
    cpuF16 0 s = 0x7e00 ∧ mxfp4ToFp16 0 s = 0 ∧
    cpuF16 8 s = 0x7e00 ∧ mxfp4ToFp16 8 s = 0x8000 := by decide

theorem half_overflows_at_143 :
    cpuF16 1 143 = 0x7c00 ∧ mxfp4ToFp16 1 143 = 0x7800 ∧
    cpuF16 9 143 = 0xfc00 ∧ mxfp4ToFp16 9 143 = 0xf800 := by decide

/-- Pointwise equality identifies every affected input and its observed bit pattern class. -/
theorem cpu_fault_partition : ∀ (n : BitVec 4) (s : BitVec 8),
    cpuFault n s = expectedFault n s := by decide

theorem subnormal_underflows : ∀ (n : BitVec 4) (s : BitVec 8), expectedFault n s = .underflow →
    f32ToF16 (e8m0ToF32 s) = 0 ∧ cpuF16 n s = fp16SignedZero (e2m1Sign n) ∧
    1 ≤ (mxfp4ToFp16 n s &&& 0x7fff).toNat ∧ (mxfp4ToFp16 n s &&& 0x7fff).toNat ≤ 3 := by decide

theorem finite_fault_counts :
    countStates 255 (fun n s => cpuFault n s == .zeroToNaN) = 224 ∧
    countStates 255 (fun n s => cpuFault n s == .halfOverflow) = 2 ∧
    countStates 255 (fun n s => cpuFault n s == .underflow) = 18 ∧
    countStates 255 (fun n s => cpuF16 n s != mxfp4ToFp16 n s) = 244 := by
  simp only [cpu_fault_partition]
  decide

/-- Equality of raw binary16 words for every input, including both signs of zero and NaN. -/
theorem wide_fp32_fix_exact : ∀ (n : BitVec 4) (s : BitVec 8),
    promotedF16 n s = mxfp4ToFp16 n s := by decide

theorem wide_fp32_fix_counts :
    countStates 255 (fun n s => promotedF16 n s != mxfp4ToFp16 n s) = 0 ∧
    countStates 256 (fun n s => promotedF16 n s != mxfp4ToFp16 n s) = 0 ∧
    ∀ n : BitVec 4, promotedF16 n 255 = 0x7e00 := by
  simp only [wide_fp32_fix_exact, bne_self_eq_false]
  decide

#print axioms typed_scale_bits
#print axioms zero_becomes_nan
#print axioms half_overflows_at_143
#print axioms cpu_fault_partition
#print axioms subnormal_underflows
#print axioms finite_fault_counts
#print axioms wide_fp32_fix_exact
#print axioms wide_fp32_fix_counts

end Mlx0325
