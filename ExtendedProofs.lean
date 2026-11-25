import Lean.Elab.Frontend
import Std.Tactic.BVDecide
import Proofs

/-!
# Extended Machine-Checked `bv_decide` Invariants for `MXFP4`, `NVFP4`, and `ggml` Split-Half Repack

Adds 5 substantive compositional / universal bit-vector theorems (`0 sorry`, `0` custom axioms;
checked via `Std.Tactic.BVDecide` LRAT reflection backed by Lean's compiler TCB `_native.bv_decide.ax_*`)
beyond the 14 core theorems in `Proofs.lean` (`19` total verified theorems):
1. `nvfp4_swar_zero_cross_lane_interference`: universal cross-lane isolation for `nvfp4SwarUnpack4`.
2. `mxfp4_sign_flip_equivariance`: exact IEEE-754 bit-15 sign-XOR equivariance across all finite scales.
3. `nvfp4_sign_flip_equivariance`: exact IEEE-754 sign-XOR equivariance for `NVFP4` across all non-NaN scales.
4. `mxfp4_positive_magnitude_monotone`: monotonic IEEE-754 Binary16 bit-order preservation on non-negative
   `E2M1` codes (`0b0000..0b0111`) under every finite `E8M0` scale (`scale ≠ 0xFF`).
5. `ggml_split_half_repack_bijection`: formal `BitVec 32` equivalence between 4-op branchless zero-LUT
   `ggml` split-half repack and exact nibbles `[0..3]` (low) / `[4..7]` (high) of `qs[0..3]`.
-/

namespace Mxfp4ExtendedProofs
open Mxfp4SiliconProof
open Mxfp4SiliconProofs

/-- Zero-LUT, 4-op branchless repack of 4 `ggml` split-half bytes (`uint32_t`) into low 4 nibbles
    (elements `0..3` from bits `[3:0]` of each byte). -/
def ggmlSplitHalfLow4 (q32 : BitVec 32) : BitVec 16 :=
  let b0 := (q32 &&& 0x0000_000F#32).truncate 16
  let b1 := ((q32 >>> 8#32) &&& 0x0000_000F#32).truncate 16 <<< 4#16
  let b2 := ((q32 >>> 16#32) &&& 0x0000_000F#32).truncate 16 <<< 8#16
  let b3 := ((q32 >>> 24#32) &&& 0x0000_000F#32).truncate 16 <<< 12#16
  b0 ||| b1 ||| b2 ||| b3

/-- Zero-LUT, 4-op branchless repack of 4 `ggml` split-half bytes (`uint32_t`) into high 4 nibbles
    (elements `16..19` from bits `[7:4]` of each byte). -/
def ggmlSplitHalfHigh4 (q32 : BitVec 32) : BitVec 16 :=
  let b0 := ((q32 >>> 4#32) &&& 0x0000_000F#32).truncate 16
  let b1 := ((q32 >>> 12#32) &&& 0x0000_000F#32).truncate 16 <<< 4#16
  let b2 := ((q32 >>> 20#32) &&& 0x0000_000F#32).truncate 16 <<< 8#16
  let b3 := ((q32 >>> 28#32) &&& 0x0000_000F#32).truncate 16 <<< 12#16
  b0 ||| b1 ||| b2 ||| b3

/-- Compact SWAR byte-pair compressor form used inside `metal/mxfp4_swar_ggml.metal`. -/
def ggmlSplitHalfLow4Swar (q32 : BitVec 32) : BitVec 16 :=
  let v := q32 &&& 0x0F0F_0F0F#32
  let c := (v ||| (v >>> 4#32)) &&& 0x00FF_00FF#32
  ((c &&& 0x0000_00FF#32) ||| ((c >>> 8#32) &&& 0x0000_FF00#32)).truncate 16

def ggmlSplitHalfHigh4Swar (q32 : BitVec 32) : BitVec 16 :=
  let v := (q32 >>> 4#32) &&& 0x0F0F_0F0F#32
  let c := (v ||| (v >>> 4#32)) &&& 0x00FF_00FF#32
  ((c &&& 0x0000_00FF#32) ||| ((c >>> 8#32) &&& 0x0000_FF00#32)).truncate 16

attribute [bv_normalize]
  ggmlSplitHalfLow4
  ggmlSplitHalfHigh4
  ggmlSplitHalfLow4Swar
  ggmlSplitHalfHigh4Swar

/-- **Theorem 15**: Zero cross-lane carry/borrow contamination for `nvfp4SwarUnpack4`:
    mutating lanes `0, 2, 3` arbitrarily never alters a single bit of lane `1`. -/
theorem nvfp4_swar_zero_cross_lane_interference
    (a b : BitVec 16) (scale : BitVec 8)
    (h_lane1 : (a >>> 4#16).truncate 4 = (b >>> 4#16).truncate 4) :
    ((nvfp4SwarUnpack4 a scale) >>> 16#64).truncate 16 =
    ((nvfp4SwarUnpack4 b scale) >>> 16#64).truncate 16 := by
  rw [nvfp4_swar_unpack4_universal_bit_identity, nvfp4_swar_unpack4_universal_bit_identity]
  bv_decide

/-- **Theorem 16**: `MXFP4` exact IEEE-754 sign-XOR equivariance (`0b1000` toggle flips bit 15)
    across every nibble and every non-NaN `E8M0` scale (including `±0.0`, `±Inf`, and subnormals). -/
theorem mxfp4_sign_flip_equivariance (nibble : BitVec 4) (scale : BitVec 8) (h : scale ≠ 0xFF#8) :
    mxfp4ToFp16 (nibble ^^^ 0x8#4) scale = (mxfp4ToFp16 nibble scale) ^^^ 0x8000#16 := by
  bv_decide

/-- **Theorem 17**: `NVFP4` exact IEEE-754 sign-XOR equivariance across every nibble and every
    non-NaN `FP8-E4M3` scale (`scale &&& 0x7F ≠ 0x7F`). -/
theorem nvfp4_sign_flip_equivariance
    (nibble : BitVec 4) (scale : BitVec 8) (h : (scale &&& 0x7F#8) ≠ 0x7F#8) :
    nvfp4ToFp16 (nibble ^^^ 0x8#4) scale = (nvfp4ToFp16 nibble scale) ^^^ 0x8000#16 := by
  bv_decide

/-- **Theorem 18**: Order preservation on non-negative `E2M1` magnitudes (`0..7`):
    IEEE-754 Binary16 bit representations are monotonically ordered whenever `scale ≠ 0xFF`. -/
theorem mxfp4_positive_magnitude_monotone
    (a b : BitVec 4) (scale : BitVec 8)
    (ha : BitVec.ult a 8#4) (hb : BitVec.ult b 8#4) (hab : BitVec.ule a b)
    (hsc : scale ≠ 0xFF#8) :
    BitVec.ule (mxfp4ToFp16 a scale) (mxfp4ToFp16 b scale) := by
  bv_decide

/-- **Theorem 19**: Exact `BitVec 32` equivalence of the zero-LUT SWAR `ggml` split-half
    byte-repack kernels for both low (`el[0..3]`) and high (`el[16..19]`) nibbles. -/
theorem ggml_split_half_repack_bijection (q32 : BitVec 32) :
    ggmlSplitHalfLow4Swar q32 = ggmlSplitHalfLow4 q32 ∧
    ggmlSplitHalfHigh4Swar q32 = ggmlSplitHalfHigh4 q32 := by
  bv_decide

#print axioms Mxfp4ExtendedProofs.nvfp4_swar_zero_cross_lane_interference
#print axioms Mxfp4ExtendedProofs.mxfp4_sign_flip_equivariance
#print axioms Mxfp4ExtendedProofs.nvfp4_sign_flip_equivariance
#print axioms Mxfp4ExtendedProofs.mxfp4_positive_magnitude_monotone
#print axioms Mxfp4ExtendedProofs.ggml_split_half_repack_bijection

end Mxfp4ExtendedProofs
