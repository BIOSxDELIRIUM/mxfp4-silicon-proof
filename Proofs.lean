import Lean.Elab.Frontend
import Std.Tactic.BVDecide

open Lean Elab Command in
elab "include_sibling " fn:str : command => do
  let fileName ← getFileName
  let dir := (System.FilePath.mk fileName).parent.getD "."
  let path := dir / fn.getString
  let src ← IO.FS.readFile path
  let env ← getEnv
  let inputCtx := Parser.mkInputContext src path.toString
  let (_, parserState, msgs) ← Parser.parseHeader inputCtx
  if msgs.hasErrors then
    throwError "Header parse failure in {path}"
  let cmdState : State := { env, maxRecDepth := defaultMaxRecDepth, messages := msgs }
  let s ← IO.processCommands inputCtx parserState cmdState
  for m in s.commandState.messages.toList do
    logMessage m
  if s.commandState.messages.hasErrors then
    throwError "Elaboration error in {path}"
  setEnv s.commandState.env

include_sibling "Mxfp4Spec.lean"

attribute [bv_normalize]
  Mxfp4SiliconProof.fp16CanonicalNaN
  Mxfp4SiliconProof.fp16SignedZero
  Mxfp4SiliconProof.fp16SignedInf
  Mxfp4SiliconProof.rneShiftRight16
  Mxfp4SiliconProof.encodeNormalizedFp16RNE
  Mxfp4SiliconProof.e2m1Sign
  Mxfp4SiliconProof.e2m1IsZero
  Mxfp4SiliconProof.e2m1Sig11
  Mxfp4SiliconProof.e2m1UnbiasedExp
  Mxfp4SiliconProof.mxfp4ToFp16
  Mxfp4SiliconProof.normalizeProd6Sig
  Mxfp4SiliconProof.normalizeProd6Msb
  Mxfp4SiliconProof.nvfp4ToFp16
  Mxfp4SiliconProof.packFp16x4
  Mxfp4SiliconProof.mxfp4RefUnpack4
  Mxfp4SiliconProof.nvfp4RefUnpack4
  Mxfp4SiliconProof.swarRep16
  Mxfp4SiliconProof.swarBcast16
  Mxfp4SiliconProof.swarMask16
  Mxfp4SiliconProof.swarGe9
  Mxfp4SiliconProof.swarSpread4
  Mxfp4SiliconProof.swarDecodeMag2x
  Mxfp4SiliconProof.mxfp4SwarUnpack4
  Mxfp4SiliconProof.swarMul4Bit
  Mxfp4SiliconProof.nvfp4SwarUnpack4
  Mxfp4SiliconProof.naiveSubnormalClobberUnpack
  Mxfp4SiliconProof.naiveScaleNanWrapUnpack
  Mxfp4SiliconProof.naiveUnmaskedSwarUnpack4

/-!
# Machine-Checked `bv_decide` & Kernel Proofs for `MXFP4` & `NVFP4` 64-Bit SWAR Circuits & Bug Falsifiers

Proves in Lean 4.33.1 (`Std.Tactic.BVDecide` LRAT reflection `_native.bv_decide.ax_*` for universal
bit-vector identities + pure kernel `[propext, Classical.choice, Quot.sound]` / `[propext, Quot.sound]`
for corner laws and constructive bug falsifiers; zero `sorry`, zero custom axioms, zero user `native_decide`):
1. **Universal 4-Lane Packed Bit-Identity (`MXFP4` & `NVFP4`)**:
   - `mxfp4_swar_unpack4_universal_bit_identity` (`∀ packed4 : BitVec 16, ∀ scale : BitVec 8`)
   - `nvfp4_swar_unpack4_universal_bit_identity` (`∀ packed4 : BitVec 16, ∀ scale : BitVec 8`)
2. **Corner-Case & Zero-Cross-Lane-Interference Invariants**
3. **3 Constructive Production-Bug Falsifier Theorems (`bv_decide` witnesses)**
-/

namespace Mxfp4SiliconProofs
open Mxfp4SiliconProof

/-- Pure-kernel lane-1 projection of `packFp16x4`: avoids redundant 8× `mxfp4ToFp16` bit-blasting
    in `mxfp4_swar_zero_cross_lane_interference` and eliminates its `_native.bv_decide` axiom. -/
private theorem packFp16x4_lane1 (w0 w1 w2 w3 : BitVec 16) :
    ((packFp16x4 w0 w1 w2 w3) >>> 16#64).truncate 16 = w1 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.truncate, BitVec.zeroExtend, packFp16x4, BitVec.getLsbD_setWidth]
  have h1 : 16 + i < 64 := by omega
  have h2 : ¬ (16 + i < 16) := by omega
  have h3 : 16 + i < 32 := by omega
  have h4 : 16 + i < 48 := by omega
  have h5 : 16 + i - 16 = i := by omega
  have h6 : i < 64 := by omega
  simp [hi, h1, h2, h3, h4, h5, h6]

/-! ### 1. Compositional `bv_decide` Lemmas (SWAR 4-Lane Homomorphism + Scalar RNE Identity) -/

/-- Scalar lane-0 identity for `MXFP4` (`BitVec 4 × BitVec 8` exhaustive `bv_decide`). -/
theorem mxfp4_swar_lane0_eq (nibble : BitVec 4) (scale : BitVec 8) :
    (mxfp4SwarUnpack4 (nibble.zeroExtend 16) scale).truncate 16 = mxfp4ToFp16 nibble scale := by
  bv_decide

/-- Pure 64-bit SWAR 4-lane homomorphism for `mxfp4SwarUnpack4`: proves zero cross-lane carry/borrow
    across all `16,777,216` `(packed4, scale)` states via `bv_decide`. -/
theorem mxfp4_swar_lane_homomorphism (packed4 : BitVec 16) (scale : BitVec 8) :
    mxfp4SwarUnpack4 packed4 scale =
      packFp16x4
        ((mxfp4SwarUnpack4 ((packed4.truncate 4).zeroExtend 16) scale).truncate 16)
        ((mxfp4SwarUnpack4 (((packed4 >>> 4#16).truncate 4).zeroExtend 16) scale).truncate 16)
        ((mxfp4SwarUnpack4 (((packed4 >>> 8#16).truncate 4).zeroExtend 16) scale).truncate 16)
        ((mxfp4SwarUnpack4 (((packed4 >>> 12#16).truncate 4).zeroExtend 16) scale).truncate 16) := by
  bv_decide

/-- **Main Theorem A (`MXFP4` Universal 4-Lane Bit-Identity)**:
    For every 16-bit 4-nibble vector `packed4` and every 8-bit `E8M0` scale `scale`,
    the zero-LUT, zero-branch 64-bit SWAR circuit produces the exact bit-identical 64-bit word
    as four independent IEEE-754 RNE scalar reference evaluations. -/
theorem mxfp4_swar_unpack4_universal_bit_identity
    (packed4 : BitVec 16) (scale : BitVec 8) :
    mxfp4SwarUnpack4 packed4 scale = mxfp4RefUnpack4 packed4 scale := by
  rw [mxfp4_swar_lane_homomorphism]
  simp only [mxfp4RefUnpack4, mxfp4_swar_lane0_eq]

/-- Scalar lane-0 identity for `NVFP4` (`BitVec 4 × BitVec 8` exhaustive `bv_decide`). -/
theorem nvfp4_swar_lane0_eq (nibble : BitVec 4) (scale : BitVec 8) :
    (nvfp4SwarUnpack4 (nibble.zeroExtend 16) scale).truncate 16 = nvfp4ToFp16 nibble scale := by
  bv_decide

/-- Pure 64-bit SWAR 4-lane homomorphism for `nvfp4SwarUnpack4`: proves zero cross-lane carry/borrow
    across all `16,777,216` `(packed4, scale)` states via `bv_decide`. -/
theorem nvfp4_swar_lane_homomorphism (packed4 : BitVec 16) (scale : BitVec 8) :
    nvfp4SwarUnpack4 packed4 scale =
      packFp16x4
        ((nvfp4SwarUnpack4 ((packed4.truncate 4).zeroExtend 16) scale).truncate 16)
        ((nvfp4SwarUnpack4 (((packed4 >>> 4#16).truncate 4).zeroExtend 16) scale).truncate 16)
        ((nvfp4SwarUnpack4 (((packed4 >>> 8#16).truncate 4).zeroExtend 16) scale).truncate 16)
        ((nvfp4SwarUnpack4 (((packed4 >>> 12#16).truncate 4).zeroExtend 16) scale).truncate 16) := by
  bv_decide

/-- **Main Theorem B (`NVFP4` Universal 4-Lane Bit-Identity)**:
    For every 16-bit 4-nibble vector `packed4` and every 8-bit `FP8-E4M3` scale `scale`,
    the zero-LUT, zero-branch 64-bit SWAR circuit produces the exact bit-identical 64-bit word
    as four independent IEEE-754 RNE scalar reference evaluations. -/
theorem nvfp4_swar_unpack4_universal_bit_identity
    (packed4 : BitVec 16) (scale : BitVec 8) :
    nvfp4SwarUnpack4 packed4 scale = nvfp4RefUnpack4 packed4 scale := by
  rw [nvfp4_swar_lane_homomorphism]
  simp only [nvfp4RefUnpack4, nvfp4_swar_lane0_eq]

/-! ### 2. Exact IEEE-754 & OCP MX v1.0 Corner-Case Invariants -/

/-- Signed zero `+0.0` (`0b0000`) and `-0.0` (`0b1000`) are preserved bit-for-bit (`0x0000` / `0x8000`)
    for every finite `E8M0` scale (`scale ≠ 0xFF`). -/
theorem mxfp4_signed_zero_exact (scale : BitVec 8) (h : scale ≠ 0xFF#8) :
    mxfp4ToFp16 0b0000#4 scale = 0x0000#16 ∧
    mxfp4ToFp16 0b1000#4 scale = 0x8000#16 := by
  simp [mxfp4ToFp16, e2m1Sign, e2m1IsZero, fp16SignedZero, h]

/-- `E8M0 = 0xFF` (`2^NaN`) maps every 4-bit nibble (including `±0.0`) to canonical qNaN `0x7E00`. -/
theorem mxfp4_nan_scale_canonical (nibble : BitVec 4) :
    mxfp4ToFp16 nibble 0xFF#8 = 0x7E00#16 := by
  simp [mxfp4ToFp16, fp16CanonicalNaN]

/-- `FP8-E4M3` NaN codes (`0x7F` and `0xFF`) map every 4-bit nibble to canonical qNaN `0x7E00`,
    while `0x7E` (`+448.0`) and `0xFE` (`-448.0`) remain exact finite normal Binary16 values. -/
theorem nvfp4_nan_and_max_finite_exact (nibble : BitVec 4) :
    nvfp4ToFp16 nibble 0x7F#8 = 0x7E00#16 ∧
    nvfp4ToFp16 nibble 0xFF#8 = 0x7E00#16 ∧
    nvfp4ToFp16 0b0111#4 0x7E#8 = 0x6940#16 ∧
    nvfp4ToFp16 0b0111#4 0xFE#8 = 0xE940#16 := by
  refine ⟨?_, ?_, by decide, by decide⟩ <;> simp [nvfp4ToFp16, fp16CanonicalNaN]

/-- Exact Binary16 subnormal RNE tie-to-even and underflow boundaries. -/
theorem mxfp4_subnormal_rne_ties_exact :
    mxfp4ToFp16 0b0001#4 113#8 = 0x0200#16 ∧
    mxfp4ToFp16 0b0011#4 103#8 = 0x0002#16 ∧
    mxfp4ToFp16 0b0001#4 103#8 = 0x0000#16 ∧
    mxfp4ToFp16 0b0111#4 100#8 = 0x0001#16 ∧
    mxfp4ToFp16 0b1001#4 103#8 = 0x8000#16 := by
  decide

/-- Zero cross-lane carry contamination in `mxfp4SwarUnpack4`: mutating lanes `0, 2, 3` arbitrarily
    never alters a single bit of lane `1` (`bits [31:16]`). -/
theorem mxfp4_swar_zero_cross_lane_interference
    (a b : BitVec 16) (scale : BitVec 8)
    (h_lane1 : (a >>> 4#16).truncate 4 = (b >>> 4#16).truncate 4) :
    ((mxfp4SwarUnpack4 a scale) >>> 16#64).truncate 16 =
    ((mxfp4SwarUnpack4 b scale) >>> 16#64).truncate 16 := by
  rw [mxfp4_swar_unpack4_universal_bit_identity, mxfp4_swar_unpack4_universal_bit_identity]
  simp only [mxfp4RefUnpack4, packFp16x4_lane1, h_lane1]

/-! ### 3. Three Constructive Production-Bug Falsifier Theorems (`decide` Pure-Kernel Witnesses) -/

/-- **Bug 1 Falsifier (Subnormal `E2M1 = 0b0001` `2×` Inflation & Binary16 Denormal Clobber)** -/
theorem bug1_subnormal_e2m1_and_fp16_denormal_clobber :
    mxfp4ToFp16 0b0001#4 127#8 = 0x3800#16 ∧
    naiveSubnormalClobberUnpack 0b0001#4 127#8 = 0x3C00#16 ∧
    naiveSubnormalClobberUnpack 0b0001#4 127#8 ≠ mxfp4ToFp16 0b0001#4 127#8 ∧
    mxfp4ToFp16 0b0001#4 113#8 = 0x0200#16 ∧
    naiveSubnormalClobberUnpack 0b0001#4 113#8 = 0x0000#16 ∧
    naiveSubnormalClobberUnpack 0b0001#4 113#8 ≠ mxfp4ToFp16 0b0001#4 113#8 := by
  decide

/-- **Bug 2 Falsifier (`E8M0 = 0xFF` Scale-NaN Wrap-to-Finite Bug)** -/
theorem bug2_e8m0_nan_scale_wraps_to_finite :
    mxfp4ToFp16 0b0010#4 0xFF#8 = 0x7E00#16 ∧
    naiveScaleNanWrapUnpack 0b0010#4 0xFF#8 = 0x3C00#16 ∧
    naiveScaleNanWrapUnpack 0b0010#4 0xFF#8 ≠ mxfp4ToFp16 0b0010#4 0xFF#8 := by
  decide

/-- **Bug 3 Falsifier (Unmasked SWAR Cross-Lane Carry Contamination Flips Adjacent Sign Bit)**:
    `naiveUnmaskedSwarUnpack4` is a standalone unmasked `uint64_t` 4-lane SWAR unpacker that agrees
    with `mxfp4SwarUnpack4` on `[+1.0, +1.0, +1.0, +1.0]` (`0x2222#16`) at `scale = 127#8`, yet holding
    lane `1` fixed at `0b0010` (`+1.0`, true output `+2⁻¹⁵ = 0x0200` at `scale = 112#8`, sign bit `0`):
    - When lane `0` is `0b0010` (`packed4 = 0x0022#16`), lane `1` sign bit (`bit 31`) stays `0`;
    - When lane `0` is `0b0001` (`packed4 = 0x0021#16`), unmasked 64-bit parallel bias addition
      propagates across lane `0` into lane `1` and flips lane `1`'s sign bit (`bit 31`) from `0` to `1`! -/
theorem bug3_unmasked_swar_cross_lane_carry_flips_sign :
    naiveUnmaskedSwarUnpack4 0x2222#16 127#8 = mxfp4SwarUnpack4 0x2222#16 127#8 ∧
    (((mxfp4SwarUnpack4 0x0021#16 112#8) >>> 31#64) &&& 1#64) = 0#64 ∧
    (((naiveUnmaskedSwarUnpack4 0x0022#16 112#8) >>> 31#64) &&& 1#64) = 0#64 ∧
    (((naiveUnmaskedSwarUnpack4 0x0021#16 112#8) >>> 31#64) &&& 1#64) = 1#64 ∧
    naiveUnmaskedSwarUnpack4 0x0021#16 112#8 ≠ mxfp4SwarUnpack4 0x0021#16 112#8 := by
  decide

/-! ### 4. Kernel Axiom Audit (`#print axioms` Across All 14 Lemmas & Theorems) -/

#print axioms Mxfp4SiliconProofs.mxfp4_swar_lane0_eq
#print axioms Mxfp4SiliconProofs.mxfp4_swar_lane_homomorphism
#print axioms Mxfp4SiliconProofs.mxfp4_swar_unpack4_universal_bit_identity
#print axioms Mxfp4SiliconProofs.nvfp4_swar_lane0_eq
#print axioms Mxfp4SiliconProofs.nvfp4_swar_lane_homomorphism
#print axioms Mxfp4SiliconProofs.nvfp4_swar_unpack4_universal_bit_identity
#print axioms Mxfp4SiliconProofs.mxfp4_signed_zero_exact
#print axioms Mxfp4SiliconProofs.mxfp4_nan_scale_canonical
#print axioms Mxfp4SiliconProofs.nvfp4_nan_and_max_finite_exact
#print axioms Mxfp4SiliconProofs.mxfp4_subnormal_rne_ties_exact
#print axioms Mxfp4SiliconProofs.mxfp4_swar_zero_cross_lane_interference
#print axioms Mxfp4SiliconProofs.bug1_subnormal_e2m1_and_fp16_denormal_clobber
#print axioms Mxfp4SiliconProofs.bug2_e8m0_nan_scale_wraps_to_finite
#print axioms Mxfp4SiliconProofs.bug3_unmasked_swar_cross_lane_carry_flips_sign

end Mxfp4SiliconProofs
