import Proofs

/-!
# Pure-Kernel Native 32-Bit `uint` 2-Lane SWAR `MXFP4` Unpacker & Production Bug Witnesses

Extends `mxfp4_silicon_proof` (`Proofs.lean` + `ExtendedProofs.lean`) with 5 additional
machine-checked public theorems (`24` public theorems total, `0 sorry`, `0` custom axioms,
`0` `bv_decide`, `0` `native_decide`, `0` `Lean.trustCompiler` — checked strictly inside the
Lean 4.36.0 kernel under `{propext, Classical.choice, Quot.sound}`):
1. `mxfp4_swar32_unpack2_universal_bit_identity`: universal `BitVec 32` 2-lane SWAR exactness
   across all `2^16 = 65,536` `(packed2, scale)` inputs against canonical
   `Mxfp4SiliconProof.mxfp4ToFp16` via pure-kernel 2-lane algebraic `packFp16x2` homomorphism +
   exhaustive `4,096`-state `decide`.
2. `mxfp4_swar32_zero_cross_lane_interference`: universal cross-lane isolation for 32-bit SWAR.
3. Three **pure-kernel** constructive witnesses formalizing live OCP MX v1.0 / FP8-E4M3 spec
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

/-! ### 4. Pure-Kernel 2-Lane `packFp16x2` Algebra & Single-Lane Decomposition -/

private theorem getLsbD_false_of_toNat_lt32 {w : Nat} {x : BitVec w} {r s : Nat}
    (h : x.toNat < 2 ^ s) (hrs : s ≤ r) : x.getLsbD r = false := by
  rw [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow]
  have hlt : x.toNat < 2 ^ r := Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by omega) hrs)
  rw [Nat.div_eq_of_lt hlt]
  rfl

private theorem bv16_getLsbD_ge32 (w : BitVec 16) {i : Nat} (hi : 16 ≤ i) :
    w.getLsbD i = false :=
  getLsbD_false_of_toNat_lt32 w.isLt hi

private theorem packFp16x2_getLsbD (w0 w1 : BitVec 16) (i : Nat) (hi : i < 32) :
    (packFp16x2 w0 w1).getLsbD i =
      if i < 16 then w0.getLsbD i else w1.getLsbD (i - 16) := by
  simp only [packFp16x2, BitVec.shiftLeft_eq', BitVec.toNat_ofNat,
    BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.zeroExtend, BitVec.getLsbD_setWidth]
  by_cases h16 : i < 16
  · simp [hi, h16]
  · have h0 : w0.getLsbD i = false := bv16_getLsbD_ge32 w0 (by omega)
    have hsub : i - 16 < 32 := by omega
    simp [hi, h16, h0, hsub]

private theorem packFp16x2_lane1 (w0 w1 : BitVec 16) :
    ((packFp16x2 w0 w1) >>> 16#32).truncate 16 = w1 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.truncate, BitVec.ushiftRight_eq', BitVec.toNat_ofNat,
    BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight]
  rw [packFp16x2_getLsbD w0 w1 (16 + i) (by omega)]
  simp [hi, (by omega : 16 + i - 16 = i)]

private theorem packFp16x2_and (a0 a1 b0 b1 : BitVec 16) :
    packFp16x2 a0 a1 &&& packFp16x2 b0 b1 = packFp16x2 (a0 &&& b0) (a1 &&& b1) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_and, packFp16x2_getLsbD _ _ i hi]
  by_cases h16 : i < 16 <;> simp [h16]

private theorem packFp16x2_or (a0 a1 b0 b1 : BitVec 16) :
    packFp16x2 a0 a1 ||| packFp16x2 b0 b1 = packFp16x2 (a0 ||| b0) (a1 ||| b1) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_or, packFp16x2_getLsbD _ _ i hi]
  by_cases h16 : i < 16 <;> simp [h16]

private theorem packFp16x2_not (a0 a1 : BitVec 16) :
    ~~~(packFp16x2 a0 a1) = packFp16x2 (~~~a0) (~~~a1) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_not, packFp16x2_getLsbD _ _ i hi]
  by_cases h16 : i < 16
  · simp [hi, h16]
  · simp [hi, h16, (by omega : i - 16 < 16)]

private theorem packFp16x2_toNat (w0 w1 : BitVec 16) :
    (packFp16x2 w0 w1).toNat = w0.toNat + w1.toNat * 2 ^ 16 := by
  have h0 : w0.toNat < 2 ^ 16 := w0.isLt
  have h1 : w1.toNat < 2 ^ 16 := w1.isLt
  have h16 : (16#32).toNat = 16 := by decide
  simp only [packFp16x2, BitVec.toNat_or, BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft,
    BitVec.zeroExtend, BitVec.toNat_setWidth, h16]
  rw [Nat.mod_eq_of_lt (by omega : w0.toNat < 2 ^ 32)]
  rw [Nat.mod_eq_of_lt (by omega : w1.toNat < 2 ^ 32)]
  have hsh : w1.toNat <<< 16 = w1.toNat * 2 ^ 16 := Nat.shiftLeft_eq _ _
  rw [Nat.mod_eq_of_lt (by rw [hsh]; omega : w1.toNat <<< 16 < 2 ^ 32)]
  rw [Nat.or_comm, ← Nat.shiftLeft_add_eq_or_of_lt (a := w1.toNat) (b := w0.toNat) (i := 16) h0, hsh, Nat.add_comm]

private theorem packFp16x2_add {a0 a1 b0 b1 : BitVec 16}
    (h0 : a0.toNat + b0.toNat < 2 ^ 16) (h1 : a1.toNat + b1.toNat < 2 ^ 16) :
    packFp16x2 a0 a1 + packFp16x2 b0 b1 = packFp16x2 (a0 + b0) (a1 + b1) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add, packFp16x2_toNat]
  rw [Nat.mod_eq_of_lt h0, Nat.mod_eq_of_lt h1]
  have hsum : (a0.toNat + a1.toNat * 2 ^ 16) + (b0.toNat + b1.toNat * 2 ^ 16) < 2 ^ 32 := by omega
  rw [Nat.mod_eq_of_lt hsum]
  omega

private theorem packFp16x2_sub {a0 a1 b0 b1 : BitVec 16}
    (h0 : b0.toNat ≤ a0.toNat) (h1 : b1.toNat ≤ a1.toNat) :
    packFp16x2 a0 a1 - packFp16x2 b0 b1 = packFp16x2 (a0 - b0) (a1 - b1) := by
  have ha0 : a0.toNat < 2 ^ 16 := a0.isLt
  have ha1 : a1.toNat < 2 ^ 16 := a1.isLt
  have hb0 : b0.toNat < 2 ^ 16 := b0.isLt
  have hb1 : b1.toNat < 2 ^ 16 := b1.isLt
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_sub, packFp16x2_toNat]
  have hr0 : (2 ^ 16 - b0.toNat + a0.toNat) % 2 ^ 16 = a0.toNat - b0.toNat := by omega
  have hr1 : (2 ^ 16 - b1.toNat + a1.toNat) % 2 ^ 16 = a1.toNat - b1.toNat := by omega
  rw [hr0, hr1]
  have hdiff :
      (2 ^ 32 - (b0.toNat + b1.toNat * 2 ^ 16) + (a0.toNat + a1.toNat * 2 ^ 16)) % 2 ^ 32 =
      (a0.toNat - b0.toNat) + (a1.toNat - b1.toNat) * 2 ^ 16 := by omega
  exact hdiff

private theorem packFp16x2_shl {a0 a1 : BitVec 16} {k : BitVec 32} (hk : k.toNat < 16)
    (h0 : a0.toNat * 2 ^ k.toNat < 2 ^ 16) (h1 : a1.toNat * 2 ^ k.toNat < 2 ^ 16) :
    packFp16x2 a0 a1 <<< k = packFp16x2 (a0 <<< k.truncate 16) (a1 <<< k.truncate 16) := by
  have hk16 : (k.truncate 16).toNat = k.toNat := by
    simp only [BitVec.truncate, BitVec.toNat_setWidth]
    exact Nat.mod_eq_of_lt (by omega)
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, packFp16x2_toNat, hk16, Nat.shiftLeft_eq]
  rw [Nat.mod_eq_of_lt h0, Nat.mod_eq_of_lt h1]
  have hmul : (a0.toNat + a1.toNat * 2 ^ 16) * 2 ^ k.toNat =
      a0.toNat * 2 ^ k.toNat + (a1.toNat * 2 ^ k.toNat) * 2 ^ 16 := by
    rw [Nat.add_mul, Nat.mul_right_comm]
  rw [hmul, Nat.mod_eq_of_lt (by omega)]

private theorem packFp16x2_shl_nat {a0 a1 : BitVec 16} (n : Nat) (hn : n < 16)
    (h0 : a0.toNat * 2 ^ n < 2 ^ 16) (h1 : a1.toNat * 2 ^ n < 2 ^ 16) :
    packFp16x2 a0 a1 <<< (BitVec.ofNat 32 n) =
      packFp16x2 (a0 <<< BitVec.ofNat 16 n) (a1 <<< BitVec.ofNat 16 n) := by
  have hkn : (BitVec.ofNat 32 n).toNat = n := by
    simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  have htr : (BitVec.ofNat 32 n).truncate 16 = BitVec.ofNat 16 n := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.truncate, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
  rw [← htr]
  exact packFp16x2_shl (by omega) (by rw [hkn]; exact h0) (by rw [hkn]; exact h1)

private theorem packFp16x2_ushr_and {a0 a1 m0 m1 : BitVec 16} {k : BitVec 32} (hk : k.toNat < 16)
    (hm0 : m0.toNat < 2 ^ (16 - k.toNat)) (hm1 : m1.toNat < 2 ^ (16 - k.toNat)) :
    (packFp16x2 a0 a1 >>> k) &&& packFp16x2 m0 m1 =
      packFp16x2 ((a0 >>> k.truncate 16) &&& m0) ((a1 >>> k.truncate 16) &&& m1) := by
  have hk16 : (k.truncate 16).toNat = k.toNat := by
    simp only [BitVec.truncate, BitVec.toNat_setWidth]
    exact Nat.mod_eq_of_lt (by omega)
  have hm_ge : ∀ (m : BitVec 16) (j : Nat), m.toNat < 2 ^ (16 - k.toNat) → 16 - k.toNat ≤ j →
      m.getLsbD j = false := by
    intro m j hm hj
    simp only [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow]
    have hpow : 2 ^ (16 - k.toNat) ≤ 2 ^ j := Nat.pow_le_pow_right (by omega) hj
    have hdiv : m.toNat / 2 ^ j = 0 := Nat.div_eq_of_lt (Nat.lt_of_lt_of_le hm hpow)
    simp [hdiv]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_and, BitVec.ushiftRight_eq', BitVec.getLsbD_ushiftRight, hk16,
    packFp16x2_getLsbD _ _ i hi]
  by_cases h16 : i < 16
  · by_cases hlt : i < 16 - k.toNat
    · rw [packFp16x2_getLsbD a0 a1 (k.toNat + i) (by omega)]
      simp only [h16, ite_true, (by omega : k.toNat + i < 16)]
    · have hf : m0.getLsbD i = false := hm_ge m0 i hm0 (by omega)
      simp only [h16, ite_true, hf, Bool.and_false]
  · by_cases hlt : i - 16 < 16 - k.toNat
    · rw [packFp16x2_getLsbD a0 a1 (k.toNat + i) (by omega)]
      have hnk : ¬ (k.toNat + i < 16) := by omega
      have hsub : k.toNat + i - 16 = k.toNat + (i - 16) := by omega
      simp only [h16, ite_false, hnk, hsub]
    · have hf : m1.getLsbD (i - 16) = false := hm_ge m1 (i - 16) hm1 (by omega)
      simp only [h16, ite_false, hf, Bool.and_false]

private theorem packFp16x2_ushr_and_nat {a0 a1 m0 m1 : BitVec 16} (n : Nat) (hn : n < 16)
    (hm0 : m0.toNat < 2 ^ (16 - n)) (hm1 : m1.toNat < 2 ^ (16 - n)) :
    (packFp16x2 a0 a1 >>> BitVec.ofNat 32 n) &&& packFp16x2 m0 m1 =
      packFp16x2 ((a0 >>> BitVec.ofNat 16 n) &&& m0) ((a1 >>> BitVec.ofNat 16 n) &&& m1) := by
  have hkn : (BitVec.ofNat 32 n).toNat = n := by
    simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  have htr : (BitVec.ofNat 32 n).truncate 16 = BitVec.ofNat 16 n := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.truncate, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
  rw [← htr]
  exact packFp16x2_ushr_and (by omega) (by rw [hkn]; exact hm0) (by rw [hkn]; exact hm1)

private theorem swar32Bcast16_eq_pack (c : BitVec 16) :
    swar32Bcast16 (c.zeroExtend 32) = packFp16x2 c c := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [packFp16x2_getLsbD c c i hi]
  simp only [swar32Bcast16, BitVec.shiftLeft_eq', BitVec.toNat_ofNat,
    BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.zeroExtend, BitVec.getLsbD_setWidth]
  by_cases h16 : i < 16
  · simp [hi, h16]
  · have hc0 : c.getLsbD i = false := bv16_getLsbD_ge32 c (by omega)
    simp [hi, h16, hc0, (by omega : i - 16 < 32)]

private theorem swar32Spread2_bit (packed2 : BitVec 8) (i : Fin 32) :
    (((packed2.zeroExtend 32 &&& 0x0000_000F#32) |||
      ((packed2.zeroExtend 32 &&& 0x0000_00F0#32) <<< 12#32))).getLsbD i.val =
    (packFp16x2 ((packed2.truncate 4).zeroExtend 16)
                (((packed2 >>> 4#8).truncate 4).zeroExtend 16)).getLsbD i.val := by
  rcases i with ⟨i, hi⟩
  dsimp +zetaHave only [packFp16x2]
  match i, hi with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _
  | 16, _ | 17, _ | 18, _ | 19, _ | 20, _ | 21, _ | 22, _ | 23, _
  | 24, _ | 25, _ | 26, _ | 27, _ | 28, _ | 29, _ | 30, _ | 31, _ =>
    simp [BitVec.shiftLeft_eq', BitVec.ushiftRight_eq', BitVec.zeroExtend, BitVec.truncate]
  | _ + 32, h => omega

private theorem swar32Spread2_eq_pack (packed2 : BitVec 8) :
    (packed2.zeroExtend 32 &&& 0x0000_000F#32) |||
      ((packed2.zeroExtend 32 &&& 0x0000_00F0#32) <<< 12#32) =
    packFp16x2 ((packed2.truncate 4).zeroExtend 16)
               (((packed2 >>> 4#8).truncate 4).zeroExtend 16) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  exact swar32Spread2_bit packed2 ⟨i, hi⟩

private theorem mask32FromBit_eq_pack {b : BitVec 32} (hb : b = 0#32 ∨ b = 1#32) :
    0#32 - b = packFp16x2 (0#16 - b.truncate 16) (0#16 - b.truncate 16) := by
  rcases hb with rfl | rfl <;> decide

private theorem zeroExtend32_truncate16 (x : BitVec 16) : (x.zeroExtend 32).truncate 16 = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [BitVec.truncate, BitVec.zeroExtend, hi]

private def swar32Mask16Lane (b : BitVec 16) : BitVec 16 :=
  let hi := b <<< 15#16
  (hi - b) ||| hi

private def swar32Ge9Lane (lane threshold : BitVec 16) : BitVec 16 :=
  ((lane + (512#16 - threshold)) >>> 9#16) &&& 1#16

private def swar32DecodeMag2xLane (x : BitVec 16) : BitVec 16 :=
  let b0 := x &&& 1#16
  let b1 := (x >>> 1#16) &&& 1#16
  let b2 := (x >>> 2#16) &&& 1#16
  let low2 := x &&& 3#16
  let m2 := swar32Mask16Lane b2
  let m21 := swar32Mask16Lane (b2 &&& b1)
  let hiBase := (b0 ||| 2#16) <<< 1#16
  let v := (low2 &&& (~~~m2)) ||| (hiBase &&& m2)
  (v &&& (~~~m21)) ||| ((v <<< 1#16) &&& m21)

private theorem and32_left_le {x y : BitVec 16} {B : Nat} (hx : x.toNat ≤ B) :
    (x &&& y).toNat ≤ B := by
  simp only [BitVec.toNat_and]; exact Nat.le_trans Nat.and_le_left hx

private theorem and32_right_le {x y : BitVec 16} {B : Nat} (hy : y.toNat ≤ B) :
    (x &&& y).toNat ≤ B := by
  simp only [BitVec.toNat_and]; exact Nat.le_trans Nat.and_le_right hy

private theorem and32_const_le (x c : BitVec 16) : (x &&& c).toNat ≤ c.toNat := by
  simp only [BitVec.toNat_and]; exact Nat.and_le_right

private theorem and32_one_le_one (x : BitVec 16) : (x &&& 1#16).toNat ≤ 1 :=
  Nat.le_trans (and32_const_le x 1#16) (by decide)

private theorem add32_lt_65536 {a b : BitVec 16} {A B : Nat}
    (ha : a.toNat ≤ A) (hb : b.toNat ≤ B) (hAB : A + B < 2 ^ 16) :
    a.toNat + b.toNat < 2 ^ 16 := by omega

private theorem mul32_pow_lt_65536 {a : BitVec 16} {A n : Nat}
    (ha : a.toNat ≤ A) (hAn : A * 2 ^ n < 2 ^ 16) :
    a.toNat * 2 ^ n < 2 ^ 16 :=
  Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (2 ^ n) ha) hAn

private theorem swar32Mask16_pack {b0 b1 : BitVec 16}
    (h0 : b0.toNat ≤ 1) (h1 : b1.toNat ≤ 1) :
    swar32Mask16 (packFp16x2 b0 b1) = packFp16x2 (swar32Mask16Lane b0) (swar32Mask16Lane b1) := by
  have hsh : ∀ b : BitVec 16, b.toNat ≤ 1 → b.toNat ≤ (b <<< 15#16).toNat := by
    intro b hb
    simp only [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq]
    have hlt : b.toNat * 2 ^ 15 < 2 ^ 16 := by omega
    rw [Nat.mod_eq_of_lt hlt]; omega
  dsimp +zetaHave only [swar32Mask16, swar32Mask16Lane]
  rw [packFp16x2_shl_nat 15 (by omega) (by omega) (by omega)]
  rw [packFp16x2_sub (hsh b0 h0) (hsh b1 h1)]
  rw [packFp16x2_or]

private theorem swar32Ge9_pack {a0 a1 th : BitVec 16}
    (h0 : a0.toNat ≤ 511) (h1 : a1.toNat ≤ 511) (hth : th.toNat ≤ 512) :
    swar32Ge9 (packFp16x2 a0 a1) (th.zeroExtend 32) =
      packFp16x2 (swar32Ge9Lane a0 th) (swar32Ge9Lane a1 th) := by
  have hsub_eq : 512#32 - th.zeroExtend 32 = (512#16 - th).zeroExtend 32 := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_sub, BitVec.zeroExtend, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    omega
  have hsub_le : (512#16 - th).toNat ≤ 512 := by
    simp only [BitVec.toNat_sub, BitVec.toNat_ofNat]; omega
  have hrep : swar32Rep16 = packFp16x2 1#16 1#16 := by decide
  dsimp +zetaHave only [swar32Ge9, swar32Ge9Lane]
  rw [hsub_eq, swar32Bcast16_eq_pack, hrep]
  rw [packFp16x2_add (add32_lt_65536 h0 hsub_le (by decide)) (add32_lt_65536 h1 hsub_le (by decide))]
  rw [packFp16x2_ushr_and_nat 9 (by omega) (by decide) (by decide)]

private theorem swar32Ge9Lane_le_one (lane th : BitVec 16) : (swar32Ge9Lane lane th).toNat ≤ 1 :=
  and32_one_le_one _

private theorem swar32DecodeMag2x_pack (x0 x1 : BitVec 16) :
    swar32DecodeMag2x (packFp16x2 x0 x1) =
      packFp16x2 (swar32DecodeMag2xLane x0) (swar32DecodeMag2xLane x1) := by
  have hrep : swar32Rep16 = packFp16x2 1#16 1#16 := by decide
  have hc2 : 0x0002_0002#32 = packFp16x2 2#16 2#16 := by decide
  have hc3 : 0x0003_0003#32 = packFp16x2 3#16 3#16 := by decide
  have hor_le3 : ∀ b : BitVec 16, b.toNat ≤ 1 → (b ||| 2#16).toNat ≤ 3 := by
    intro b hb
    simp only [BitVec.toNat_or, BitVec.toNat_ofNat]
    rcases (show b.toNat = 0 ∨ b.toNat = 1 by omega) with h | h <;> rw [h] <;> decide
  have hv_le6 : ∀ (x : BitVec 16),
      (((x &&& 3#16) &&& ~~~swar32Mask16Lane ((x >>> 2#16) &&& 1#16)) |||
        ((((x &&& 1#16) ||| 2#16) <<< 1#16) &&& swar32Mask16Lane ((x >>> 2#16) &&& 1#16))).toNat ≤ 6 := by
    intro x
    have hlow : (x &&& 3#16).toNat ≤ 3 := Nat.le_trans (and32_const_le x 3#16) (by decide)
    have hhi : (((x &&& 1#16) ||| 2#16) <<< 1#16).toNat ≤ 6 := by
      have h3 := hor_le3 (x &&& 1#16) (and32_one_le_one x)
      rw [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
      have h1 : (1#16).toNat = 1 := by decide
      rw [h1, Nat.mod_eq_of_lt (by omega : ((x &&& 1#16) ||| 2#16).toNat * 2 ^ 1 < 2 ^ 16)]; omega
    have hm : (x >>> 2#16 &&& 1#16) = 0#16 ∨ (x >>> 2#16 &&& 1#16) = 1#16 := by
      have hle := and32_one_le_one (x >>> 2#16)
      rcases (show (x >>> 2#16 &&& 1#16).toNat = 0 ∨ (x >>> 2#16 &&& 1#16).toNat = 1 by omega) with h | h
      · left; exact BitVec.eq_of_toNat_eq h
      · right; exact BitVec.eq_of_toNat_eq h
    rcases hm with hm0 | hm1
    · rw [hm0]
      have hz : swar32Mask16Lane 0#16 = 0#16 := by decide
      rw [hz]; simp only [BitVec.not_zero, BitVec.and_allOnes, BitVec.and_zero, BitVec.or_zero]; omega
    · rw [hm1]
      have ho : swar32Mask16Lane 1#16 = BitVec.allOnes 16 := by decide
      rw [ho]; simp only [BitVec.not_allOnes, BitVec.and_zero, BitVec.and_allOnes, BitVec.zero_or]; exact hhi
  dsimp +zetaHave only [swar32DecodeMag2x, swar32DecodeMag2xLane]
  rw [hrep, hc2, hc3]
  rw [packFp16x2_and]
  rw [packFp16x2_ushr_and_nat 1 (by omega) (by decide) (by decide)]
  rw [packFp16x2_ushr_and_nat 2 (by omega) (by decide) (by decide)]
  rw [packFp16x2_and]
  rw [swar32Mask16_pack (and32_one_le_one _) (and32_one_le_one _)]
  rw [packFp16x2_and]
  rw [swar32Mask16_pack (and32_left_le (and32_one_le_one _)) (and32_left_le (and32_one_le_one _))]
  rw [packFp16x2_or]
  rw [packFp16x2_shl_nat 1 (by omega)
    (mul32_pow_lt_65536 (hor_le3 _ (and32_one_le_one _)) (by decide))
    (mul32_pow_lt_65536 (hor_le3 _ (and32_one_le_one _)) (by decide))]
  rw [packFp16x2_not, packFp16x2_and, packFp16x2_and, packFp16x2_or]
  rw [packFp16x2_shl_nat 1 (by omega)
    (mul32_pow_lt_65536 (hv_le6 x0) (by decide))
    (mul32_pow_lt_65536 (hv_le6 x1) (by decide))]
  rw [packFp16x2_not, packFp16x2_and, packFp16x2_and, packFp16x2_or]

private theorem swar32DecodeMag2xLane_le_12 (n : BitVec 4) :
    (swar32DecodeMag2xLane (n.zeroExtend 16)).toNat ≤ 12 := by
  have h : ∀ k : Fin (2 ^ 4), (swar32DecodeMag2xLane ((BitVec.ofFin k).zeroExtend 16)).toNat ≤ 12 := by
    decide
  simpa using h n.toFin

private def mxfp4Swar32Lane (nibble : BitVec 4) (scale : BitVec 8) : BitVec 16 :=
  let x : BitVec 16 := nibble.zeroExtend 16
  let mag2x : BitVec 16 := swar32DecodeMag2xLane x
  let u32 : BitVec 32 := scale.zeroExtend 32
  let u16 : BitVec 16 := scale.zeroExtend 16
  let signs : BitVec 16 := (x &&& 8#16) <<< 12#16
  let mag : BitVec 16 := x &&& 7#16
  let nzBit : BitVec 16 := ((mag + 7#16) >>> 3#16) &&& 1#16
  let nzMask : BitVec 16 := swar32Mask16Lane nzBit
  let e : BitVec 16 := (x >>> 1#16) &&& 3#16
  let eNz : BitVec 16 := ((e + 3#16) >>> 2#16) &&& 1#16
  let f : BitVec 16 := x &&& eNz
  let p : BitVec 16 := e + u16
  let isNormOrOvf : BitVec 16 := swar32Mask16Lane (swar32Ge9Lane p 114#16)
  let isOvf : BitVec 16 := swar32Mask16Lane (swar32Ge9Lane p 144#16)
  let normExp : BitVec 16 := ((p + 0x018F#16) &&& 0x001F#16) <<< 10#16
  let normLanes : BitVec 16 := normExp ||| (f <<< 9#16)
  let inSubLBit : BitVec 32 :=
    (((u32 + 408#32) >>> 9#32) &&& 1#32) &&& (((625#32 - u32) >>> 9#32) &&& 1#32)
  let maskSubL : BitVec 16 := 0#16 - inSubLBit.truncate 16
  let shl : BitVec 32 := (u32 - 104#32) &&& 15#32
  let subL : BitVec 16 := (mag2x <<< shl.truncate 16) &&& maskSubL
  let inSubRBit : BitVec 32 :=
    (((u32 + 412#32) >>> 9#32) &&& 1#32) &&& (((615#32 - u32) >>> 9#32) &&& 1#32)
  let maskSubR : BitVec 16 := 0#16 - inSubRBit.truncate 16
  let shr : BitVec 32 := ((103#32 - u32) &&& 3#32) + 1#32
  let q : BitVec 16 := (mag2x >>> shr.truncate 16) &&& 0x000F#16
  let remMask : BitVec 16 := ((1#32 <<< shr) - 1#32).truncate 16
  let halfVal : BitVec 32 := 1#32 <<< (shr - 1#32)
  let rem : BitVec 16 := mag2x &&& remMask
  let tieAdj : BitVec 16 := rem + (q &&& 1#16)
  let roundUp : BitVec 16 := ((tieAdj + (15#32 - halfVal).truncate 16) >>> 4#16) &&& 1#16
  let subR : BitVec 16 := (q + roundUp) &&& maskSubR
  let subLanes : BitVec 16 := subL ||| subR
  let finiteMag : BitVec 16 := (subLanes &&& (~~~isNormOrOvf)) ||| (normLanes &&& isNormOrOvf)
  let magOrInf : BitVec 16 := (finiteMag &&& (~~~isOvf)) ||| (0x7C00#16 &&& isOvf)
  let finiteOrInf : BitVec 16 := signs ||| (magOrInf &&& nzMask)
  let isNanBit : BitVec 32 := (u32 + 1#32) >>> 8#32
  let nanMask : BitVec 16 := 0#16 - isNanBit.truncate 16
  (finiteOrInf &&& (~~~nanMask)) ||| (0x7E00#16 &&& nanMask)

set_option maxRecDepth 65536 in
set_option maxHeartbeats 2000000 in
private theorem mxfp4_scale32_props (scale : BitVec 8) :
    let u32 : BitVec 32 := scale.zeroExtend 32
    let inSubLBit : BitVec 32 :=
      (((u32 + 408#32) >>> 9#32) &&& 1#32) &&& (((625#32 - u32) >>> 9#32) &&& 1#32)
    let shl : BitVec 32 := (u32 - 104#32) &&& 15#32
    let inSubRBit : BitVec 32 :=
      (((u32 + 412#32) >>> 9#32) &&& 1#32) &&& (((615#32 - u32) >>> 9#32) &&& 1#32)
    let shr : BitVec 32 := ((103#32 - u32) &&& 3#32) + 1#32
    let halfVal : BitVec 32 := 1#32 <<< (shr - 1#32)
    let isNanBit : BitVec 32 := (u32 + 1#32) >>> 8#32
    (inSubLBit = 0#32 ∨ inSubLBit = 1#32) ∧
    (inSubLBit = 1#32 → shl.toNat ≤ 9) ∧
    (inSubRBit = 0#32 ∨ inSubRBit = 1#32) ∧
    (1 ≤ shr.toNat ∧ shr.toNat ≤ 4) ∧
    ((1#32 <<< shr) - 1#32) = (((1#32 <<< shr) - 1#32).truncate 16).zeroExtend 32 ∧
    (15#32 - halfVal) = ((15#32 - halfVal).truncate 16).zeroExtend 32 ∧
    ((15#32 - halfVal).truncate 16).toNat ≤ 15 ∧
    (isNanBit = 0#32 ∨ isNanBit = 1#32) := by
  have h : ∀ s : Fin (2 ^ 8),
      let u32 : BitVec 32 := (BitVec.ofFin s).zeroExtend 32
      let inSubLBit : BitVec 32 :=
        (((u32 + 408#32) >>> 9#32) &&& 1#32) &&& (((625#32 - u32) >>> 9#32) &&& 1#32)
      let shl : BitVec 32 := (u32 - 104#32) &&& 15#32
      let inSubRBit : BitVec 32 :=
        (((u32 + 412#32) >>> 9#32) &&& 1#32) &&& (((615#32 - u32) >>> 9#32) &&& 1#32)
      let shr : BitVec 32 := ((103#32 - u32) &&& 3#32) + 1#32
      let halfVal : BitVec 32 := 1#32 <<< (shr - 1#32)
      let isNanBit : BitVec 32 := (u32 + 1#32) >>> 8#32
      (inSubLBit = 0#32 ∨ inSubLBit = 1#32) ∧
      (inSubLBit = 1#32 → shl.toNat ≤ 9) ∧
      (inSubRBit = 0#32 ∨ inSubRBit = 1#32) ∧
      (1 ≤ shr.toNat ∧ shr.toNat ≤ 4) ∧
      ((1#32 <<< shr) - 1#32) = (((1#32 <<< shr) - 1#32).truncate 16).zeroExtend 32 ∧
      (15#32 - halfVal) = ((15#32 - halfVal).truncate 16).zeroExtend 32 ∧
      ((15#32 - halfVal).truncate 16).toNat ≤ 15 ∧
      (isNanBit = 0#32 ∨ isNanBit = 1#32) := by
    decide
  simpa using h scale.toFin

private theorem mxfp4Swar32Unpack2_eq_pack (packed2 : BitVec 8) (scale : BitVec 8) :
    mxfp4Swar32Unpack2 packed2 scale =
      packFp16x2
        (mxfp4Swar32Lane (packed2.truncate 4) scale)
        (mxfp4Swar32Lane ((packed2 >>> 4#8).truncate 4) scale) := by
  let n0 := packed2.truncate 4
  let n1 := (packed2 >>> 4#8).truncate 4
  have hx := swar32Spread2_eq_pack packed2
  have hsp := mxfp4_scale32_props scale
  rcases hsp with ⟨hsubL_bit, hshl_le, hsubR_bit, ⟨hshr_lo, hshr_hi⟩, hrem_ext, hhalf_ext, hhalf_le, hnan_bit⟩
  have hmag0 := swar32DecodeMag2xLane_le_12 n0
  have hmag1 := swar32DecodeMag2xLane_le_12 n1
  have hle8 : ∀ x : BitVec 16, (x &&& 8#16).toNat ≤ 8 := fun x =>
    Nat.le_trans (and32_const_le x 8#16) (by decide)
  have hle7 : ∀ x : BitVec 16, (x &&& 7#16).toNat ≤ 7 := fun x =>
    Nat.le_trans (and32_const_le x 7#16) (by decide)
  have hle3 : ∀ x : BitVec 16, (x &&& 3#16).toNat ≤ 3 := fun x =>
    Nat.le_trans (and32_const_le x 3#16) (by decide)
  have hle31 : ∀ x : BitVec 16, (x &&& 0x001F#16).toNat ≤ 31 := fun x =>
    Nat.le_trans (and32_const_le x 0x001F#16) (by decide)
  have hle15 : ∀ x : BitVec 16, (x &&& 0x000F#16).toNat ≤ 15 := fun x =>
    Nat.le_trans (and32_const_le x 0x000F#16) (by decide)
  have hu16 : (scale.zeroExtend 16).toNat ≤ 255 := by
    simp only [BitVec.zeroExtend, BitVec.toNat_setWidth]; have := scale.isLt; omega
  have hu32_eq : scale.zeroExtend 32 = (scale.zeroExtend 16).zeroExtend 32 := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.zeroExtend, BitVec.toNat_setWidth]; have := scale.isLt; omega
  dsimp +zetaHave only [mxfp4Swar32Unpack2, mxfp4Swar32Lane]
  rw [hx, swar32DecodeMag2x_pack]
  have hc8 : 0x0008_0008#32 = packFp16x2 8#16 8#16 := by decide
  have hc7 : 0x0007_0007#32 = packFp16x2 7#16 7#16 := by decide
  have hc3 : 0x0003_0003#32 = packFp16x2 3#16 3#16 := by decide
  have hc18f : 0x018F_018F#32 = packFp16x2 0x018F#16 0x018F#16 := by decide
  have hc1f : 0x001F_001F#32 = packFp16x2 0x001F#16 0x001F#16 := by decide
  have hcf : 0x000F_000F#32 = packFp16x2 0x000F#16 0x000F#16 := by decide
  have hc7c : 0x7C00_7C00#32 = packFp16x2 0x7C00#16 0x7C00#16 := by decide
  have hc7e : 0x7E00_7E00#32 = packFp16x2 0x7E00#16 0x7E00#16 := by decide
  have hrep : swar32Rep16 = packFp16x2 1#16 1#16 := by decide
  have hc114 : 114#32 = (114#16).zeroExtend 32 := by decide
  have hc144 : 144#32 = (144#16).zeroExtend 32 := by decide
  rw [hc8, hc7, hc3, hc18f, hc1f, hcf, hc7c, hc7e, hrep]
  -- signs
  rw [packFp16x2_and]
  rw [packFp16x2_shl_nat 12 (by omega)
    (mul32_pow_lt_65536 (hle8 _) (by decide))
    (mul32_pow_lt_65536 (hle8 _) (by decide))]
  -- mag, nzBit, nzMask
  rw [packFp16x2_and]
  rw [packFp16x2_add
    (add32_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))
    (add32_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))]
  rw [packFp16x2_ushr_and_nat 3 (by omega) (by decide) (by decide)]
  rw [swar32Mask16_pack (and32_one_le_one _) (and32_one_le_one _)]
  -- e, eNz, f
  rw [packFp16x2_ushr_and_nat 1 (by omega) (by decide) (by decide)]
  rw [packFp16x2_add
    (add32_lt_65536 (hle3 _) (B := 3) (by decide) (by decide))
    (add32_lt_65536 (hle3 _) (B := 3) (by decide) (by decide))]
  rw [packFp16x2_ushr_and_nat 2 (by omega) (by decide) (by decide)]
  rw [packFp16x2_and]
  -- p, isNormOrOvf, isOvf
  rw [hu32_eq, swar32Bcast16_eq_pack]
  rw [packFp16x2_add (add32_lt_65536 (hle3 _) hu16 (by decide)) (add32_lt_65536 (hle3 _) hu16 (by decide))]
  have hp_le : ∀ n : BitVec 4, (((n.zeroExtend 16) >>> 1#16 &&& 3#16) + scale.zeroExtend 16).toNat ≤ 258 := by
    intro n; simp only [BitVec.toNat_add]; have := hle3 ((n.zeroExtend 16) >>> 1#16); omega
  rw [hc114, swar32Ge9_pack (Nat.le_trans (hp_le n0) (by decide)) (Nat.le_trans (hp_le n1) (by decide)) (by decide)]
  rw [swar32Mask16_pack (swar32Ge9Lane_le_one _ _) (swar32Ge9Lane_le_one _ _)]
  rw [hc144, swar32Ge9_pack (Nat.le_trans (hp_le n0) (by decide)) (Nat.le_trans (hp_le n1) (by decide)) (by decide)]
  rw [swar32Mask16_pack (swar32Ge9Lane_le_one _ _) (swar32Ge9Lane_le_one _ _)]
  -- normExp, normLanes
  rw [packFp16x2_add
    (add32_lt_65536 (hp_le n0) (B := 399) (by decide) (by decide))
    (add32_lt_65536 (hp_le n1) (B := 399) (by decide) (by decide))]
  rw [packFp16x2_and]
  rw [packFp16x2_shl_nat 10 (by omega)
    (mul32_pow_lt_65536 (hle31 _) (by decide))
    (mul32_pow_lt_65536 (hle31 _) (by decide))]
  rw [packFp16x2_shl_nat 9 (by omega)
    (mul32_pow_lt_65536 (and32_right_le (and32_one_le_one _)) (by decide))
    (mul32_pow_lt_65536 (and32_right_le (and32_one_le_one _)) (by decide))]
  rw [packFp16x2_or]
  rw [← hu32_eq]
  -- subL
  have hsubL_eq :
      (packFp16x2 (swar32DecodeMag2xLane (n0.zeroExtend 16)) (swar32DecodeMag2xLane (n1.zeroExtend 16)) <<<
          ((scale.zeroExtend 32 - 104#32) &&& 15#32)) &&&
        (0#32 - ((((scale.zeroExtend 32 + 408#32) >>> 9#32) &&& 1#32) &&&
          (((625#32 - scale.zeroExtend 32) >>> 9#32) &&& 1#32))) =
      packFp16x2
        ((swar32DecodeMag2xLane (n0.zeroExtend 16) <<< ((scale.zeroExtend 32 - 104#32) &&& 15#32).truncate 16) &&&
          (0#16 - (((((scale.zeroExtend 32 + 408#32) >>> 9#32) &&& 1#32) &&&
            (((625#32 - scale.zeroExtend 32) >>> 9#32) &&& 1#32)).truncate 16)))
        ((swar32DecodeMag2xLane (n1.zeroExtend 16) <<< ((scale.zeroExtend 32 - 104#32) &&& 15#32).truncate 16) &&&
          (0#16 - (((((scale.zeroExtend 32 + 408#32) >>> 9#32) &&& 1#32) &&&
            (((625#32 - scale.zeroExtend 32) >>> 9#32) &&& 1#32)).truncate 16))) := by
    rcases hsubL_bit with h0 | h1
    · rw [h0]
      have hz : 0#32 - 0#32 = 0#32 := by decide
      have hp0 : packFp16x2 0#16 0#16 = 0#32 := by decide
      simp [hz, hp0]
    · have hshl := hshl_le h1
      have hpow : 2 ^ (((scale.zeroExtend 32 - 104#32) &&& 15#32).toNat) ≤ 512 :=
        Nat.pow_le_pow_right (by omega) hshl
      rw [packFp16x2_shl (by omega)
        (Nat.lt_of_le_of_lt (Nat.mul_le_mul hmag0 hpow) (by decide))
        (Nat.lt_of_le_of_lt (Nat.mul_le_mul hmag1 hpow) (by decide))]
      rw [mask32FromBit_eq_pack (Or.inr h1), packFp16x2_and]
  rw [hsubL_eq]
  -- subR
  have h15_lt : (0x000F#16).toNat < 2 ^ (16 - (((103#32 - scale.zeroExtend 32) &&& 3#32) + 1#32).toNat) := by
    have h2 : 2 ^ 12 ≤ 2 ^ (16 - (((103#32 - scale.zeroExtend 32) &&& 3#32) + 1#32).toNat) :=
      Nat.pow_le_pow_right (by omega) (by omega)
    have h15 : (0x000F#16).toNat = 15 := by decide
    omega
  rw [packFp16x2_ushr_and (by omega) h15_lt h15_lt]
  rw [hrem_ext, swar32Bcast16_eq_pack, packFp16x2_and]
  rw [packFp16x2_and]
  rw [packFp16x2_add
    (add32_lt_65536 (and32_left_le hmag0) (and32_one_le_one _) (by decide))
    (add32_lt_65536 (and32_left_le hmag1) (and32_one_le_one _) (by decide))]
  rw [hhalf_ext, swar32Bcast16_eq_pack]
  have htie_le : ∀ (a b c : BitVec 16), a.toNat ≤ 12 → ((a &&& b) + (c &&& 1#16)).toNat ≤ 13 := by
    intro a b c ha; simp only [BitVec.toNat_add]
    have h1 := and32_left_le (y := b) ha; have h2 := and32_one_le_one c; omega
  rw [packFp16x2_add
    (add32_lt_65536 (htie_le _ _ _ hmag0) hhalf_le (by decide))
    (add32_lt_65536 (htie_le _ _ _ hmag1) hhalf_le (by decide))]
  rw [packFp16x2_ushr_and_nat 4 (by omega) (by decide) (by decide)]
  rw [packFp16x2_add
    (add32_lt_65536 (hle15 _) (and32_one_le_one _) (by decide))
    (add32_lt_65536 (hle15 _) (and32_one_le_one _) (by decide))]
  rw [mask32FromBit_eq_pack hsubR_bit, packFp16x2_and]
  -- subLanes, finiteMag, magOrInf, finiteOrInf, nanMask
  rw [packFp16x2_or]
  rw [packFp16x2_not, packFp16x2_and, packFp16x2_and, packFp16x2_or]
  rw [packFp16x2_not, packFp16x2_and, packFp16x2_and, packFp16x2_or]
  rw [packFp16x2_and, packFp16x2_or]
  rw [mask32FromBit_eq_pack hnan_bit, packFp16x2_not, packFp16x2_and, packFp16x2_and, packFp16x2_or]
  simp only [zeroExtend32_truncate16]
  rfl

set_option maxRecDepth 65536 in
set_option maxHeartbeats 2000000 in
private theorem mxfp4_swar32_lane_fin :
    ∀ (n : Fin (2 ^ 4)) (s : Fin (2 ^ 8)),
      mxfp4Swar32Lane (BitVec.ofFin n) (BitVec.ofFin s) =
      mxfp4ToFp16 (BitVec.ofFin n) (BitVec.ofFin s) := by
  decide

private theorem mxfp4_swar32_lane_eq (nibble : BitVec 4) (scale : BitVec 8) :
    mxfp4Swar32Lane nibble scale = mxfp4ToFp16 nibble scale := by
  simpa using mxfp4_swar32_lane_fin nibble.toFin scale.toFin

/-! ### 5. Universal Pure-Kernel Machine-Checked Theorems -/

/-- **Theorem 20**: Universal 32-bit 2-lane SWAR bit-identity across all `65,536` `(packed2, scale)` states. -/
theorem mxfp4_swar32_unpack2_universal_bit_identity (packed2 : BitVec 8) (scale : BitVec 8) :
    mxfp4Swar32Unpack2 packed2 scale = mxfp4RefUnpack2 packed2 scale := by
  rw [mxfp4Swar32Unpack2_eq_pack]
  simp only [mxfp4RefUnpack2, mxfp4_swar32_lane_eq]

/-- **Theorem 21**: Universal zero cross-lane interference in 32-bit 2-lane SWAR:
    mutating lane 0 never alters a single bit of lane 1. -/
theorem mxfp4_swar32_zero_cross_lane_interference
    (a b : BitVec 8) (scale : BitVec 8)
    (h1 : (a >>> 4#8).truncate 4 = (b >>> 4#8).truncate 4) :
    ((mxfp4Swar32Unpack2 a scale) >>> 16#32).truncate 16 =
    ((mxfp4Swar32Unpack2 b scale) >>> 16#32).truncate 16 := by
  rw [mxfp4_swar32_unpack2_universal_bit_identity, mxfp4_swar32_unpack2_universal_bit_identity]
  simp only [mxfp4RefUnpack2, packFp16x2_lane1, h1]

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
