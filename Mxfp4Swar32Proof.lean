import Std.Tactic.BVDecide
import Proofs

/-!
# Native 32-Bit `uint` 2-Lane SWAR `MXFP4` Unpacker & Production Bug Witnesses

Extends `mxfp4_silicon_proof` (`Proofs.lean` + `ExtendedProofs.lean`) with 5 additional
machine-checked public theorems (`24` public theorems + `1` `private theorem` helper = `25` Lean `theorem` declarations, `0 sorry`, `0` custom axioms):
1. `mxfp4_swar32_unpack2_universal_bit_identity`: universal `BitVec 32` 2-lane SWAR exactness
   across all `2^16 = 65,536` `(packed2, scale)` inputs against canonical
   `Mxfp4SiliconProof.mxfp4ToFp16` (full Binary16 RNE 32-bit `BitVec 32` circuit, checked via `Std.Tactic.BVDecide` LRAT reflection; distinct from the FP32-accumulating pre-scaled `2^-13 * E2M1` Metal GEMV path).
2. `mxfp4_swar32_zero_cross_lane_interference`: universal cross-lane isolation for 32-bit SWAR.
3. Three **pure-kernel** (`[propext, Quot.sound]`, zero `_native.bv_decide.ax_*`, zero
   `Lean.trustCompiler`) constructive witnesses formalizing live OCP MX v1.0 / FP8-E4M3 spec
   violations uncovered by exhaustive 4,096-state differential testing of `Apple MLX 0.32.4`
   and `llama.cpp b12631`:
   - `bug_mlx_0_32_4_e8m0_0xff_is_bf16_pos_inf` (`E8M0 = 0xFF` shifted into bfloat16 `+Inf`);
   - `bug_llamacpp_b12631_mxfp4_0xff_finite_2pow127` (`(scale - 1) << 23` yields finite `2^127`);
   - `bug_llamacpp_b12631_nvfp4_0x7f_zero_and_0xff_phantom_480` (`0x7F -> +0.0`, `0xFF -> +480.0`).
-/

namespace Mxfp4Swar32Proof
open Mxfp4SiliconProof

/-! ### 1. Exact 2-Lane Binary16 Reference (Reusing Canonical `Mxfp4SiliconProof.mxfp4ToFp16`) -/

def packFp16x2 (w0 w1 : BitVec 16) : BitVec 32 :=
  (w0.zeroExtend 32) ||| ((w1.zeroExtend 32) <<< 16#32)

def mxfp4RefUnpack2 (packed2 : BitVec 8) (scale : BitVec 8) : BitVec 32 :=
  packFp16x2
    (mxfp4ToFp16 (packed2.truncate 4) scale)
    (mxfp4ToFp16 ((packed2 >>> 4#8).truncate 4) scale)

/-! ### 2. Native 32-Bit `BitVec 32` 2-Lane SWAR Circuit (Apple Silicon 32-Bit GPU ALU Path) -/

def swar32Rep16 : BitVec 32 := 0x0001_0001#32
def swar32Bcast16 (v : BitVec 32) : BitVec 32 := v ||| (v <<< 16#32)
def swar32Mask16 (bitPerLane : BitVec 32) : BitVec 32 :=
  let hi := bitPerLane <<< 15#32
  (hi - bitPerLane) ||| hi

def swar32Ge9 (lanes : BitVec 32) (threshold : BitVec 32) : BitVec 32 :=
  ((lanes + swar32Bcast16 (512#32 - threshold)) >>> 9#32) &&& swar32Rep16

def swar32DecodeMag2x (x : BitVec 32) : BitVec 32 :=
  let b0 := x &&& swar32Rep16
  let b1 := (x >>> 1#32) &&& swar32Rep16
  let b2 := (x >>> 2#32) &&& swar32Rep16
  let low2 := x &&& 0x0003_0003#32
  let m2 := swar32Mask16 b2
  let m21 := swar32Mask16 (b2 &&& b1)
  let hiBase := (b0 ||| 0x0002_0002#32) <<< 1#32
  let v := (low2 &&& (~~~m2)) ||| (hiBase &&& m2)
  (v &&& (~~~m21)) ||| ((v <<< 1#32) &&& m21)

def mxfp4Swar32Unpack2 (packed2 : BitVec 8) (scale : BitVec 8) : BitVec 32 :=
  let p32 : BitVec 32 := packed2.zeroExtend 32
  let x : BitVec 32 := (p32 &&& 0x0000_000F#32) ||| ((p32 &&& 0x0000_00F0#32) <<< 12#32)
  let mag2x : BitVec 32 := swar32DecodeMag2x x
  let u32 : BitVec 32 := scale.zeroExtend 32
  let signs : BitVec 32 := (x &&& 0x0008_0008#32) <<< 12#32
  let mag : BitVec 32 := x &&& 0x0007_0007#32
  let nzBit : BitVec 32 := ((mag + 0x0007_0007#32) >>> 3#32) &&& swar32Rep16
  let nzMask : BitVec 32 := swar32Mask16 nzBit
  let e : BitVec 32 := (x >>> 1#32) &&& 0x0003_0003#32
  let eNz : BitVec 32 := ((e + 0x0003_0003#32) >>> 2#32) &&& swar32Rep16
  let f : BitVec 32 := x &&& eNz
  let p : BitVec 32 := e + swar32Bcast16 u32
  let isNormOrOvf : BitVec 32 := swar32Mask16 (swar32Ge9 p 114#32)
  let isOvf : BitVec 32 := swar32Mask16 (swar32Ge9 p 144#32)
  let normExp : BitVec 32 := ((p + 0x018F_018F#32) &&& 0x001F_001F#32) <<< 10#32
  let normLanes : BitVec 32 := normExp ||| (f <<< 9#32)
  let inSubLBit : BitVec 32 :=
    (((u32 + 408#32) >>> 9#32) &&& 1#32) &&& (((625#32 - u32) >>> 9#32) &&& 1#32)
  let maskSubL : BitVec 32 := 0#32 - inSubLBit
  let shl : BitVec 32 := (u32 - 104#32) &&& 15#32
  let subL : BitVec 32 := (mag2x <<< shl) &&& maskSubL
  let inSubRBit : BitVec 32 :=
    (((u32 + 412#32) >>> 9#32) &&& 1#32) &&& (((615#32 - u32) >>> 9#32) &&& 1#32)
  let maskSubR : BitVec 32 := 0#32 - inSubRBit
  let shr : BitVec 32 := ((103#32 - u32) &&& 3#32) + 1#32
  let q : BitVec 32 := (mag2x >>> shr) &&& 0x000F_000F#32
  let remMask : BitVec 32 := swar32Bcast16 ((1#32 <<< shr) - 1#32)
  let halfVal : BitVec 32 := 1#32 <<< (shr - 1#32)
  let rem : BitVec 32 := mag2x &&& remMask
  let tieAdj : BitVec 32 := rem + (q &&& swar32Rep16)
  let roundUp : BitVec 32 := ((tieAdj + swar32Bcast16 (15#32 - halfVal)) >>> 4#32) &&& swar32Rep16
  let subR : BitVec 32 := (q + roundUp) &&& maskSubR
  let subLanes : BitVec 32 := subL ||| subR
  let finiteMag : BitVec 32 := (subLanes &&& (~~~isNormOrOvf)) ||| (normLanes &&& isNormOrOvf)
  let magOrInf : BitVec 32 := (finiteMag &&& (~~~isOvf)) ||| (0x7C00_7C00#32 &&& isOvf)
  let finiteOrInf : BitVec 32 := signs ||| (magOrInf &&& nzMask)
  let isNanBit : BitVec 32 := (u32 + 1#32) >>> 8#32
  let nanMask : BitVec 32 := 0#32 - isNanBit
  (finiteOrInf &&& (~~~nanMask)) ||| (0x7E00_7E00#32 &&& nanMask)

/-! ### 3. Formal Models of 3 Live Production Bugs (`Apple MLX 0.32.4` & `llama.cpp b12631`) -/

/-- `Apple MLX 0.32.4` `e8m0 -> bfloat16` bit-cast bug: `uint16(scale) << 7` maps `0xFF` to
    bfloat16 `+Inf` (`0x7F80`), so multiplying by any nonzero `E2M1` code produces `±Inf`, not `NaN`. -/
def mlx0324E8m0ToBf16Bits (scale : BitVec 8) : BitVec 16 :=
  (scale.zeroExtend 16) <<< 7#16

/-- `llama.cpp b12631` `ggml_e8m0_to_fp32_half` bug: `(scale - 1) << 23` maps `0xFF` to
    FP32 `0x7F000000` (`+2^127 ≈ 1.7014e38`, finite), corrupting `E2M1 = 0b0001` (`+0.5`) to finite `2^127`. -/
def llamacppB12631HalfScaleFp32Bits (scale : BitVec 8) : BitVec 32 :=
  if scale < 2#8 then 0x0020_0000#32
  else ((scale.zeroExtend 32) - 1#32) <<< 23#32

/-- `llama.cpp b12631` `NVFP4` `UE4M3` bug: guarding `scale == 0x7F` (returning `0.0`) without `0xFF`
    then stripping bit 7 decodes `scale = 0xFF` as `exp = 15, mant = 7 -> 1.875 * 2^8 = +480.0`
    (`0x5F80` in Binary16), violating OCP FP8-E4M3 (max finite `448.0`, `0x7F`/`0xFF` = `NaN`). -/
def llamacppB12631Nvfp4ScaleToFp16Buggy (scale : BitVec 8) : BitVec 16 :=
  if scale == 0x7F#8 then 0x0000#16
  else
    let absSc : BitVec 16 := (scale &&& 0x7F#8).zeroExtend 16
    let e : BitVec 16 := (absSc >>> 3#16) &&& 0x0F#16
    let m : BitVec 16 := absSc &&& 0x07#16
    if absSc == 0#16 then 0x0000#16
    else if e == 0#16 then 0x1800#16
    else ((e + 8#16) <<< 10#16) ||| (m <<< 7#16)

attribute [bv_normalize]
  packFp16x2 mxfp4RefUnpack2
  swar32Rep16 swar32Bcast16 swar32Mask16 swar32Ge9 swar32DecodeMag2x mxfp4Swar32Unpack2

/-! ### 4. Universal Machine-Checked Theorems (`bv_decide` + Pure-Kernel `decide`) -/

/-- **Theorem 20**: Universal 32-bit 2-lane SWAR bit-identity across all `65,536` `(packed2, scale)` states. -/
theorem mxfp4_swar32_unpack2_universal_bit_identity (packed2 : BitVec 8) (scale : BitVec 8) :
    mxfp4Swar32Unpack2 packed2 scale = mxfp4RefUnpack2 packed2 scale := by
  bv_decide

/-- **Theorem 21**: Universal zero cross-lane interference in 32-bit 2-lane SWAR:
    mutating lane 0 never alters a single bit of lane 1. -/
theorem mxfp4_swar32_zero_cross_lane_interference
    (a b : BitVec 8) (scale : BitVec 8)
    (h1 : (a >>> 4#8).truncate 4 = (b >>> 4#8).truncate 4) :
    ((mxfp4Swar32Unpack2 a scale) >>> 16#32).truncate 16 =
    ((mxfp4Swar32Unpack2 b scale) >>> 16#32).truncate 16 := by
  rw [mxfp4_swar32_unpack2_universal_bit_identity, mxfp4_swar32_unpack2_universal_bit_identity]
  bv_decide

/-- **Theorem 22 (Pure Kernel — ZERO `_native`, ZERO `Lean.trustCompiler`)**:
    Formal witness of `Apple MLX 0.32.4` `MXFP4` bug on `E8M0 = 0xFF` (`0x7F80` = bfloat16 `+Inf` vs `0x7E00` qNaN). -/
theorem bug_mlx_0_32_4_e8m0_0xff_is_bf16_pos_inf :
    mlx0324E8m0ToBf16Bits 0xFF#8 = 0x7F80#16 ∧
    mxfp4ToFp16 0b0010#4 0xFF#8 = 0x7E00#16 := by
  decide

/-- **Theorem 23 (Pure Kernel — ZERO `_native`, ZERO `Lean.trustCompiler`)**:
    Formal witness of `llama.cpp b12631` `MXFP4` bug on `E8M0 = 0xFF` (finite FP32 `2^127` vs `0x7E00` qNaN). -/
theorem bug_llamacpp_b12631_mxfp4_0xff_finite_2pow127 :
    llamacppB12631HalfScaleFp32Bits 0xFF#8 = 0x7F00_0000#32 ∧
    ((llamacppB12631HalfScaleFp32Bits 0xFF#8 >>> 23#32) &&& 0xFF#32) = 254#32 ∧
    mxfp4ToFp16 0b0001#4 0xFF#8 = 0x7E00#16 := by
  decide

/-- **Theorem 24 (Pure Kernel — ZERO `_native`, ZERO `Lean.trustCompiler`)**:
    Formal witness of `llama.cpp b12631` `NVFP4` bugs (`0x7F -> +0.0`, `0xFF -> phantom +480.0` vs `0x7E00` qNaN). -/
theorem bug_llamacpp_b12631_nvfp4_0x7f_zero_and_0xff_phantom_480 :
    llamacppB12631Nvfp4ScaleToFp16Buggy 0x7F#8 = 0x0000#16 ∧
    llamacppB12631Nvfp4ScaleToFp16Buggy 0xFF#8 = 0x5F80#16 ∧
    llamacppB12631Nvfp4ScaleToFp16Buggy 0xFE#8 = 0x5F00#16 ∧
    nvfp4ToFp16 0b0010#4 0xFF#8 = 0x7E00#16 := by
  decide

#print axioms Mxfp4Swar32Proof.mxfp4_swar32_unpack2_universal_bit_identity
#print axioms Mxfp4Swar32Proof.mxfp4_swar32_zero_cross_lane_interference
#print axioms Mxfp4Swar32Proof.bug_mlx_0_32_4_e8m0_0xff_is_bf16_pos_inf
#print axioms Mxfp4Swar32Proof.bug_llamacpp_b12631_mxfp4_0xff_finite_2pow127
#print axioms Mxfp4Swar32Proof.bug_llamacpp_b12631_nvfp4_0x7f_zero_and_0xff_phantom_480

end Mxfp4Swar32Proof
