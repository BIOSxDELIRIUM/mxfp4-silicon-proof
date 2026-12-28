import Mxfp4Spec

/-!
# Pure-Kernel Lean 4.36.0 Proofs for `MXFP4` & `NVFP4` 64-Bit SWAR Circuits & Bug Falsifiers

Proves in Lean 4.36.0 using ONLY standard kernel axioms (`[propext, Classical.choice, Quot.sound]` /
`[propext, Quot.sound]`; zero `sorry`, zero custom axioms, zero `native_decide`, zero compiler
reflection):
1. **Universal 4-Lane Packed Bit-Identity (`MXFP4` & `NVFP4`)**:
   - `mxfp4_swar_unpack4_universal_bit_identity` (`∀ packed4 : BitVec 16, ∀ scale : BitVec 8`)
   - `nvfp4_swar_unpack4_universal_bit_identity` (`∀ packed4 : BitVec 16, ∀ scale : BitVec 8`)
2. **Corner-Case & Zero-Cross-Lane-Interference Invariants**
3. **3 Constructive Production-Bug Falsifier Theorems (`decide` pure-kernel witnesses)**
-/

namespace Mxfp4SiliconProofs
open Mxfp4SiliconProof

/-! ### 0. Pure-Kernel 4-Lane SWAR (`packFp16x4`) Algebraic Homomorphism Library -/

private theorem getLsbD_false_of_toNat_lt {w : Nat} {x : BitVec w} {r s : Nat}
    (h : x.toNat < 2 ^ s) (hrs : s ≤ r) : x.getLsbD r = false := by
  rw [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow]
  have hlt : x.toNat < 2 ^ r := Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by omega) hrs)
  rw [Nat.div_eq_of_lt hlt]
  rfl

private theorem bv16_getLsbD_ge (w : BitVec 16) {i : Nat} (hi : 16 ≤ i) : w.getLsbD i = false :=
  getLsbD_false_of_toNat_lt w.isLt hi

private theorem add_lt_65536 {a b A B : Nat} (ha : a ≤ A) (hb : b ≤ B) (h : A + B < 65536) :
    a + b < 65536 := by omega

private theorem mul_pow_lt_65536 {a B p : Nat} (ha : a ≤ B) (h : B * p < 65536) :
    a * p < 65536 := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right p ha) h

private theorem packFp16x4_getLsbD (w0 w1 w2 w3 : BitVec 16) (i : Nat) (hi : i < 64) :
    (packFp16x4 w0 w1 w2 w3).getLsbD i =
      if i < 16 then w0.getLsbD i
      else if i < 32 then w1.getLsbD (i - 16)
      else if i < 48 then w2.getLsbD (i - 32)
      else w3.getLsbD (i - 48) := by
  simp only [packFp16x4, BitVec.shiftLeft_eq', BitVec.toNat_ofNat,
    BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.zeroExtend, BitVec.getLsbD_setWidth]
  by_cases h16 : i < 16
  · have h32 : i < 32 := by omega
    have h48 : i < 48 := by omega
    simp [hi, h16, h32, h48]
  · have hw0 : w0.getLsbD i = false := bv16_getLsbD_ge w0 (by omega)
    by_cases h32 : i < 32
    · have h48 : i < 48 := by omega
      have hsub : i - 16 < 16 := by omega
      have hsub64 : i - 16 < 64 := by omega
      simp [hi, h16, h32, h48, hsub, hsub64, hw0]
    · have hw1 : w1.getLsbD (i - 16) = false := bv16_getLsbD_ge w1 (by omega)
      by_cases h48 : i < 48
      · have hsub : i - 32 < 16 := by omega
        have hsub64 : i - 32 < 64 := by omega
        simp [hi, h16, h32, h48, hsub, hsub64, hw0, hw1]
      · have hw2 : w2.getLsbD (i - 32) = false := bv16_getLsbD_ge w2 (by omega)
        have hsub : i - 48 < 16 := by omega
        have hsub64 : i - 48 < 64 := by omega
        simp [hi, h16, h32, h48, hsub, hsub64, hw0, hw1, hw2]

theorem packFp16x4_lane0 (w0 w1 w2 w3 : BitVec 16) :
    (packFp16x4 w0 w1 w2 w3).truncate 16 = w0 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hi64 : i < 64 := by omega
  simp [BitVec.truncate, packFp16x4_getLsbD _ _ _ _ i hi64, hi]

theorem packFp16x4_lane1 (w0 w1 w2 w3 : BitVec 16) :
    ((packFp16x4 w0 w1 w2 w3) >>> 16#64).truncate 16 = w1 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hi64 : 16 + i < 64 := by omega
  have h1 : ¬ (16 + i < 16) := by omega
  have h2 : 16 + i < 32 := by omega
  have hsub : 16 + i - 16 = i := by omega
  simp [BitVec.truncate, BitVec.ushiftRight_eq', packFp16x4_getLsbD _ _ _ _ (16 + i) hi64,
    hi, h1, h2, hsub]

private theorem packFp16x4_eq_append (w0 w1 w2 w3 : BitVec 16) :
    packFp16x4 w0 w1 w2 w3 = BitVec.cast (by omega) ((w3 ++ w2) ++ (w1 ++ w0)) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [packFp16x4_getLsbD _ _ _ _ i hi]
  simp only [BitVec.getLsbD_cast, BitVec.getLsbD_append]
  by_cases h16 : i < 16
  · have h32 : i < 32 := by omega
    simp [h16, h32]
  · by_cases h32 : i < 32
    · simp [h16, h32]
    · by_cases h48 : i < 48
      · have hsub : i - 32 < 16 := by omega
        simp [h16, h32, h48, hsub]
      · have hsub : ¬ (i - 32 < 16) := by omega
        have heq : i - 32 - 16 = i - 48 := by omega
        simp [h16, h32, h48, hsub, heq]

private theorem packFp16x4_toNat (w0 w1 w2 w3 : BitVec 16) :
    (packFp16x4 w0 w1 w2 w3).toNat =
      w0.toNat + 0x1_0000 * w1.toNat + 0x1_0000_0000 * w2.toNat + 0x1_0000_0000_0000 * w3.toNat := by
  rw [packFp16x4_eq_append]
  simp only [BitVec.toNat_cast, BitVec.toNat_append]
  have hw0 : w0.toNat < 2 ^ 16 := w0.isLt
  have hw1 : w1.toNat < 2 ^ 16 := w1.isLt
  have hw2 : w2.toNat < 2 ^ 16 := w2.isLt
  have hlo : (w1.toNat <<< 16 ||| w0.toNat) = w1.toNat * 65536 + w0.toNat := by
    rw [← Nat.shiftLeft_add_eq_or_of_lt (a := w1.toNat) (b := w0.toNat) (i := 16) hw0, Nat.shiftLeft_eq]
  have hhi : (w3.toNat <<< 16 ||| w2.toNat) = w3.toNat * 65536 + w2.toNat := by
    rw [← Nat.shiftLeft_add_eq_or_of_lt (a := w3.toNat) (b := w2.toNat) (i := 16) hw2, Nat.shiftLeft_eq]
  have hlo_lt : (w1.toNat <<< 16 ||| w0.toNat) < 2 ^ 32 := by rw [hlo]; omega
  rw [← Nat.shiftLeft_add_eq_or_of_lt
    (a := w3.toNat <<< 16 ||| w2.toNat) (b := w1.toNat <<< 16 ||| w0.toNat) (i := 32) hlo_lt]
  rw [Nat.shiftLeft_eq, hhi, hlo]
  omega

private theorem packFp16x4_and (a0 a1 a2 a3 b0 b1 b2 b3 : BitVec 16) :
    packFp16x4 a0 a1 a2 a3 &&& packFp16x4 b0 b1 b2 b3 =
      packFp16x4 (a0 &&& b0) (a1 &&& b1) (a2 &&& b2) (a3 &&& b3) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_and, packFp16x4_getLsbD _ _ _ _ i hi]
  by_cases h16 : i < 16
  · simp [h16]
  · by_cases h32 : i < 32
    · simp [h16, h32]
    · by_cases h48 : i < 48 <;> simp [h16, h32, h48]

private theorem packFp16x4_or (a0 a1 a2 a3 b0 b1 b2 b3 : BitVec 16) :
    packFp16x4 a0 a1 a2 a3 ||| packFp16x4 b0 b1 b2 b3 =
      packFp16x4 (a0 ||| b0) (a1 ||| b1) (a2 ||| b2) (a3 ||| b3) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_or, packFp16x4_getLsbD _ _ _ _ i hi]
  by_cases h16 : i < 16
  · simp [h16]
  · by_cases h32 : i < 32
    · simp [h16, h32]
    · by_cases h48 : i < 48 <;> simp [h16, h32, h48]

private theorem packFp16x4_xor (a0 a1 a2 a3 b0 b1 b2 b3 : BitVec 16) :
    packFp16x4 a0 a1 a2 a3 ^^^ packFp16x4 b0 b1 b2 b3 =
      packFp16x4 (a0 ^^^ b0) (a1 ^^^ b1) (a2 ^^^ b2) (a3 ^^^ b3) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor, packFp16x4_getLsbD _ _ _ _ i hi]
  by_cases h16 : i < 16
  · simp [h16]
  · by_cases h32 : i < 32
    · simp [h16, h32]
    · by_cases h48 : i < 48 <;> simp [h16, h32, h48]

private theorem packFp16x4_not (a0 a1 a2 a3 : BitVec 16) :
    ~~~(packFp16x4 a0 a1 a2 a3) = packFp16x4 (~~~a0) (~~~a1) (~~~a2) (~~~a3) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_not, hi, decide_true, Bool.true_and, packFp16x4_getLsbD _ _ _ _ i hi]
  by_cases h16 : i < 16
  · simp [h16]
  · by_cases h32 : i < 32
    · have h : i - 16 < 16 := by omega
      simp [h16, h32, h]
    · by_cases h48 : i < 48
      · have h : i - 32 < 16 := by omega
        simp [h16, h32, h48, h]
      · have h : i - 48 < 16 := by omega
        simp [h16, h32, h48, h]

private theorem packFp16x4_add {a0 a1 a2 a3 b0 b1 b2 b3 : BitVec 16}
    (h0 : a0.toNat + b0.toNat < 65536)
    (h1 : a1.toNat + b1.toNat < 65536)
    (h2 : a2.toNat + b2.toNat < 65536)
    (h3 : a3.toNat + b3.toNat < 65536) :
    packFp16x4 a0 a1 a2 a3 + packFp16x4 b0 b1 b2 b3 =
      packFp16x4 (a0 + b0) (a1 + b1) (a2 + b2) (a3 + b3) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add, packFp16x4_toNat]
  rw [Nat.mod_eq_of_lt (by omega : _ < 2 ^ 64)]
  rw [Nat.mod_eq_of_lt (by omega : a0.toNat + b0.toNat < 2 ^ 16)]
  rw [Nat.mod_eq_of_lt (by omega : a1.toNat + b1.toNat < 2 ^ 16)]
  rw [Nat.mod_eq_of_lt (by omega : a2.toNat + b2.toNat < 2 ^ 16)]
  rw [Nat.mod_eq_of_lt (by omega : a3.toNat + b3.toNat < 2 ^ 16)]
  omega

private theorem packFp16x4_sub {a0 a1 a2 a3 b0 b1 b2 b3 : BitVec 16}
    (h0 : b0.toNat ≤ a0.toNat)
    (h1 : b1.toNat ≤ a1.toNat)
    (h2 : b2.toNat ≤ a2.toNat)
    (h3 : b3.toNat ≤ a3.toNat) :
    packFp16x4 a0 a1 a2 a3 - packFp16x4 b0 b1 b2 b3 =
      packFp16x4 (a0 - b0) (a1 - b1) (a2 - b2) (a3 - b3) := by
  have ha0 : a0.toNat < 65536 := a0.isLt
  have ha1 : a1.toNat < 65536 := a1.isLt
  have ha2 : a2.toNat < 65536 := a2.isLt
  have ha3 : a3.toNat < 65536 := a3.isLt
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_sub, packFp16x4_toNat]
  have hs0 : (2 ^ 16 - b0.toNat + a0.toNat) % 2 ^ 16 = a0.toNat - b0.toNat := by omega
  have hs1 : (2 ^ 16 - b1.toNat + a1.toNat) % 2 ^ 16 = a1.toNat - b1.toNat := by omega
  have hs2 : (2 ^ 16 - b2.toNat + a2.toNat) % 2 ^ 16 = a2.toNat - b2.toNat := by omega
  have hs3 : (2 ^ 16 - b3.toNat + a3.toNat) % 2 ^ 16 = a3.toNat - b3.toNat := by omega
  rw [hs0, hs1, hs2, hs3]
  omega

private theorem packFp16x4_shl {a0 a1 a2 a3 : BitVec 16} {k : BitVec 64}
    (hk : k.toNat < 16)
    (h0 : a0.toNat * 2 ^ k.toNat < 65536)
    (h1 : a1.toNat * 2 ^ k.toNat < 65536)
    (h2 : a2.toNat * 2 ^ k.toNat < 65536)
    (h3 : a3.toNat * 2 ^ k.toNat < 65536) :
    packFp16x4 a0 a1 a2 a3 <<< k =
      packFp16x4 (a0 <<< k.truncate 16) (a1 <<< k.truncate 16)
                 (a2 <<< k.truncate 16) (a3 <<< k.truncate 16) := by
  have hkt : (k.truncate 16).toNat = k.toNat := by
    simp only [BitVec.truncate, BitVec.toNat_setWidth]
    exact Nat.mod_eq_of_lt (by omega)
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, packFp16x4_toNat, hkt, Nat.shiftLeft_eq]
  rw [Nat.mod_eq_of_lt h0, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt h3]
  have hmul :
      (a0.toNat + 0x1_0000 * a1.toNat + 0x1_0000_0000 * a2.toNat + 0x1_0000_0000_0000 * a3.toNat) * 2 ^ k.toNat =
      a0.toNat * 2 ^ k.toNat + 0x1_0000 * (a1.toNat * 2 ^ k.toNat) +
        0x1_0000_0000 * (a2.toNat * 2 ^ k.toNat) + 0x1_0000_0000_0000 * (a3.toNat * 2 ^ k.toNat) := by
    simp only [Nat.add_mul, Nat.mul_assoc]
  rw [hmul]
  rw [Nat.mod_eq_of_lt (by omega : _ < 2 ^ 64)]

private theorem packFp16x4_shl_nat {a0 a1 a2 a3 : BitVec 16} (n : Nat)
    (hn : n < 16)
    (h0 : a0.toNat * 2 ^ n < 65536)
    (h1 : a1.toNat * 2 ^ n < 65536)
    (h2 : a2.toNat * 2 ^ n < 65536)
    (h3 : a3.toNat * 2 ^ n < 65536) :
    packFp16x4 a0 a1 a2 a3 <<< BitVec.ofNat 64 n =
      packFp16x4 (a0 <<< BitVec.ofNat 16 n) (a1 <<< BitVec.ofNat 16 n)
                 (a2 <<< BitVec.ofNat 16 n) (a3 <<< BitVec.ofNat 16 n) := by
  have hk : (BitVec.ofNat 64 n).toNat = n := by
    simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  have htr : (BitVec.ofNat 64 n).truncate 16 = BitVec.ofNat 16 n := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.truncate, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
  have h := packFp16x4_shl (a0 := a0) (a1 := a1) (a2 := a2) (a3 := a3) (k := BitVec.ofNat 64 n)
    (by omega) (by rw [hk]; exact h0) (by rw [hk]; exact h1) (by rw [hk]; exact h2) (by rw [hk]; exact h3)
  simpa only [htr] using h

private theorem packFp16x4_ushr_and {a0 a1 a2 a3 m : BitVec 16} {k : BitVec 64}
    (hk : k.toNat < 16)
    (hm : m.toNat < 2 ^ (16 - k.toNat)) :
    (packFp16x4 a0 a1 a2 a3 >>> k) &&& packFp16x4 m m m m =
      packFp16x4 ((a0 >>> k.truncate 16) &&& m) ((a1 >>> k.truncate 16) &&& m)
                 ((a2 >>> k.truncate 16) &&& m) ((a3 >>> k.truncate 16) &&& m) := by
  have hkt : (k.truncate 16).toNat = k.toNat := by
    simp only [BitVec.truncate, BitVec.toNat_setWidth]
    exact Nat.mod_eq_of_lt (by omega)
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.ushiftRight_eq', BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
    packFp16x4_getLsbD _ _ _ _ i hi, hkt]
  by_cases h16 : i < 16
  · simp only [h16, ite_true]
    by_cases hlt : i + k.toNat < 16
    · have hi64 : k.toNat + i < 64 := by omega
      have h16' : k.toNat + i < 16 := by omega
      rw [packFp16x4_getLsbD _ _ _ _ (k.toNat + i) hi64]
      simp [h16']
    · have hmf : m.getLsbD i = false := getLsbD_false_of_toNat_lt hm (by omega)
      simp [hmf]
  · by_cases h32 : i < 32
    · simp only [h16, h32, ite_false, ite_true]
      by_cases hlt : (i - 16) + k.toNat < 16
      · have hi64 : k.toNat + i < 64 := by omega
        have h1 : ¬ (k.toNat + i < 16) := by omega
        have h2 : k.toNat + i < 32 := by omega
        have heq : k.toNat + i - 16 = k.toNat + (i - 16) := by omega
        rw [packFp16x4_getLsbD _ _ _ _ (k.toNat + i) hi64]
        simp [h1, h2, heq]
      · have hmf : m.getLsbD (i - 16) = false := getLsbD_false_of_toNat_lt hm (by omega)
        simp [hmf]
    · by_cases h48 : i < 48
      · simp only [h16, h32, h48, ite_false, ite_true]
        by_cases hlt : (i - 32) + k.toNat < 16
        · have hi64 : k.toNat + i < 64 := by omega
          have h1 : ¬ (k.toNat + i < 16) := by omega
          have h2 : ¬ (k.toNat + i < 32) := by omega
          have h3 : k.toNat + i < 48 := by omega
          have heq : k.toNat + i - 32 = k.toNat + (i - 32) := by omega
          rw [packFp16x4_getLsbD _ _ _ _ (k.toNat + i) hi64]
          simp [h1, h2, h3, heq]
        · have hmf : m.getLsbD (i - 32) = false := getLsbD_false_of_toNat_lt hm (by omega)
          simp [hmf]
      · simp only [h16, h32, h48, ite_false]
        by_cases hlt : (i - 48) + k.toNat < 16
        · have hi64 : k.toNat + i < 64 := by omega
          have h1 : ¬ (k.toNat + i < 16) := by omega
          have h2 : ¬ (k.toNat + i < 32) := by omega
          have h3 : ¬ (k.toNat + i < 48) := by omega
          have heq : k.toNat + i - 48 = k.toNat + (i - 48) := by omega
          rw [packFp16x4_getLsbD _ _ _ _ (k.toNat + i) hi64]
          simp [h1, h2, h3, heq]
        · have hmf : m.getLsbD (i - 48) = false := getLsbD_false_of_toNat_lt hm (by omega)
          simp [hmf]

private theorem packFp16x4_ushr_and_nat {a0 a1 a2 a3 m : BitVec 16} (n : Nat)
    (hn : n < 16) (hm : m.toNat < 2 ^ (16 - n)) :
    (packFp16x4 a0 a1 a2 a3 >>> BitVec.ofNat 64 n) &&& packFp16x4 m m m m =
      packFp16x4 ((a0 >>> BitVec.ofNat 16 n) &&& m) ((a1 >>> BitVec.ofNat 16 n) &&& m)
                 ((a2 >>> BitVec.ofNat 16 n) &&& m) ((a3 >>> BitVec.ofNat 16 n) &&& m) := by
  have hk : (BitVec.ofNat 64 n).toNat = n := by
    simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  have htr : (BitVec.ofNat 64 n).truncate 16 = BitVec.ofNat 16 n := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.truncate, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
  have h := packFp16x4_ushr_and (a0 := a0) (a1 := a1) (a2 := a2) (a3 := a3) (m := m)
    (k := BitVec.ofNat 64 n) (by omega) (by rw [hk]; exact hm)
  simpa only [htr] using h

private theorem swarBcast16_eq_pack (c : BitVec 16) :
    swarBcast16 (c.zeroExtend 64) = packFp16x4 c c c c := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [packFp16x4_getLsbD _ _ _ _ i hi]
  simp only [swarBcast16, BitVec.shiftLeft_eq', BitVec.toNat_ofNat,
    BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.zeroExtend, BitVec.getLsbD_setWidth]
  by_cases h16 : i < 16
  · have h32 : i < 32 := by omega
    simp [hi, h16, h32]
  · have hc0 : c.getLsbD i = false := bv16_getLsbD_ge c (by omega)
    by_cases h32 : i < 32
    · have hsub : i - 16 < 16 := by omega
      have hsub64 : i - 16 < 64 := by omega
      simp [hi, h16, h32, hsub, hsub64, hc0]
    · have hc1 : c.getLsbD (i - 16) = false := bv16_getLsbD_ge c (by omega)
      by_cases h48 : i < 48
      · have hsub : i - 32 < 16 := by omega
        have hsub64 : i - 32 < 64 := by omega
        simp [hi, h16, h32, h48, hsub, hsub64, hc0, hc1]
      · have hc2 : c.getLsbD (i - 32) = false := bv16_getLsbD_ge c (by omega)
        have hsub32_64 : i - 32 < 64 := by omega
        have hnot16 : ¬ (i - 32 < 16) := by omega
        have heq : i - 32 - 16 = i - 48 := by omega
        simp [hi, h16, h32, h48, hsub32_64, hnot16, heq, hc0, hc1, hc2, (by omega : i - 48 < 64)]

private theorem swarSpread4_bit (packed4 : BitVec 16) (i : Fin 64) :
    (swarSpread4 packed4).getLsbD i.val =
      (packFp16x4
        ((packed4.truncate 4).zeroExtend 16)
        (((packed4 >>> 4#16).truncate 4).zeroExtend 16)
        (((packed4 >>> 8#16).truncate 4).zeroExtend 16)
        (((packed4 >>> 12#16).truncate 4).zeroExtend 16)).getLsbD i.val := by
  rcases i with ⟨i, hi⟩
  dsimp +zetaHave only [swarSpread4, packFp16x4]
  match i, hi with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _
  | 16, _ | 17, _ | 18, _ | 19, _ | 20, _ | 21, _ | 22, _ | 23, _
  | 24, _ | 25, _ | 26, _ | 27, _ | 28, _ | 29, _ | 30, _ | 31, _
  | 32, _ | 33, _ | 34, _ | 35, _ | 36, _ | 37, _ | 38, _ | 39, _
  | 40, _ | 41, _ | 42, _ | 43, _ | 44, _ | 45, _ | 46, _ | 47, _
  | 48, _ | 49, _ | 50, _ | 51, _ | 52, _ | 53, _ | 54, _ | 55, _
  | 56, _ | 57, _ | 58, _ | 59, _ | 60, _ | 61, _ | 62, _ | 63, _ =>
    simp [BitVec.shiftLeft_eq', BitVec.ushiftRight_eq', BitVec.zeroExtend, BitVec.truncate]
  | _ + 64, h => omega

private theorem swarSpread4_eq_pack (packed4 : BitVec 16) :
    swarSpread4 packed4 =
      packFp16x4
        ((packed4.truncate 4).zeroExtend 16)
        (((packed4 >>> 4#16).truncate 4).zeroExtend 16)
        (((packed4 >>> 8#16).truncate 4).zeroExtend 16)
        (((packed4 >>> 12#16).truncate 4).zeroExtend 16) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  exact swarSpread4_bit packed4 ⟨i, hi⟩

private theorem zeroExtend64_truncate16 (x : BitVec 16) : (x.zeroExtend 64).truncate 16 = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [BitVec.truncate, BitVec.zeroExtend, hi]

private theorem maskFromBit_eq_pack {b : BitVec 64} (hb : b = 0#64 ∨ b = 1#64) :
    0#64 - b = packFp16x4 (0#16 - b.truncate 16) (0#16 - b.truncate 16)
                          (0#16 - b.truncate 16) (0#16 - b.truncate 16) := by
  rcases hb with rfl | rfl <;> decide

/-! ### 1. Single-Lane 16-Bit SWAR Models & Algebraic Lane Decomposition -/

private def swarMask16Lane (b : BitVec 16) : BitVec 16 :=
  let hi := b <<< 15#16
  (hi - b) ||| hi

private def swarGe9Lane (lane threshold : BitVec 16) : BitVec 16 :=
  ((lane + (512#16 - threshold)) >>> 9#16) &&& 1#16

private def swarDecodeMag2xLane (x : BitVec 16) : BitVec 16 :=
  let b0 := x &&& 1#16
  let b1 := (x >>> 1#16) &&& 1#16
  let b2 := (x >>> 2#16) &&& 1#16
  let low2 := x &&& 3#16
  let m2 := swarMask16Lane b2
  let m21 := swarMask16Lane (b2 &&& b1)
  let hiBase := (b0 ||| 2#16) <<< 1#16
  let v := (low2 &&& (~~~m2)) ||| (hiBase &&& m2)
  (v &&& (~~~m21)) ||| ((v <<< 1#16) &&& m21)

private theorem swarMask16_pack {b0 b1 b2 b3 : BitVec 16}
    (h0 : b0.toNat ≤ 1) (h1 : b1.toNat ≤ 1) (h2 : b2.toNat ≤ 1) (h3 : b3.toNat ≤ 1) :
    swarMask16 (packFp16x4 b0 b1 b2 b3) =
      packFp16x4 (swarMask16Lane b0) (swarMask16Lane b1)
                 (swarMask16Lane b2) (swarMask16Lane b3) := by
  dsimp +zetaHave only [swarMask16, swarMask16Lane]
  rw [packFp16x4_shl_nat 15 (by omega) (by omega) (by omega) (by omega) (by omega)]
  have hle : ∀ b : BitVec 16, b.toNat ≤ 1 → b.toNat ≤ (b <<< 15#16).toNat := by
    intro b hb
    simp only [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, BitVec.toNat_ofNat,
      Nat.shiftLeft_eq]
    have : b.toNat = 0 ∨ b.toNat = 1 := by omega
    rcases this with h | h <;> simp [h]
  rw [packFp16x4_sub (hle b0 h0) (hle b1 h1) (hle b2 h2) (hle b3 h3)]
  rw [packFp16x4_or]

private theorem swarGe9_pack {a0 a1 a2 a3 thr : BitVec 16}
    (h0 : a0.toNat ≤ 511) (h1 : a1.toNat ≤ 511) (h2 : a2.toNat ≤ 511) (h3 : a3.toNat ≤ 511)
    (ht1 : 1 ≤ thr.toNat) (ht2 : thr.toNat ≤ 512) :
    swarGe9 (packFp16x4 a0 a1 a2 a3) (thr.zeroExtend 64) =
      packFp16x4 (swarGe9Lane a0 thr) (swarGe9Lane a1 thr)
                 (swarGe9Lane a2 thr) (swarGe9Lane a3 thr) := by
  dsimp +zetaHave only [swarGe9, swarGe9Lane]
  have hsub : (512#64 - thr.zeroExtend 64) = (512#16 - thr).zeroExtend 64 := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_sub, BitVec.zeroExtend, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    have hthr_mod : thr.toNat % 2 ^ 64 = thr.toNat := Nat.mod_eq_of_lt (by omega)
    omega
  have hsub_le : (512#16 - thr).toNat ≤ 511 := by
    simp only [BitVec.toNat_sub, BitVec.toNat_ofNat]
    omega
  rw [hsub, swarBcast16_eq_pack]
  rw [packFp16x4_add (by omega) (by omega) (by omega) (by omega)]
  have hrep : swarRep16 = packFp16x4 1#16 1#16 1#16 1#16 := by decide
  rw [hrep]
  exact packFp16x4_ushr_and_nat 9 (by omega) (by decide)

private theorem swarGe9Lane_le_one (a thr : BitVec 16) : (swarGe9Lane a thr).toNat ≤ 1 := by
  dsimp +zetaHave only [swarGe9Lane]
  simp only [BitVec.toNat_and, BitVec.toNat_ofNat]
  exact Nat.le_trans Nat.and_le_right (by decide)

private theorem and_const_le (x c : BitVec 16) : (x &&& c).toNat ≤ c.toNat := by
  simp only [BitVec.toNat_and]
  exact Nat.and_le_right

private theorem and_left_le {x y : BitVec 16} {B : Nat} (hx : x.toNat ≤ B) :
    (x &&& y).toNat ≤ B := by
  simp only [BitVec.toNat_and]
  exact Nat.le_trans Nat.and_le_left hx

private theorem and_right_le {x y : BitVec 16} {B : Nat} (hy : y.toNat ≤ B) :
    (x &&& y).toNat ≤ B := by
  simp only [BitVec.toNat_and]
  exact Nat.le_trans Nat.and_le_right hy

private theorem and_one_le_one (x : BitVec 16) : (x &&& 1#16).toNat ≤ 1 :=
  Nat.le_trans (and_const_le x 1#16) (by decide)

private theorem bv16_eq_zero_or_one {a : BitVec 16} (ha : a.toNat ≤ 1) : a = 0#16 ∨ a = 1#16 := by
  rcases (show a.toNat = 0 ∨ a.toNat = 1 by omega) with h | h
  · left; apply BitVec.eq_of_toNat_eq; exact h
  · right; apply BitVec.eq_of_toNat_eq; exact h

private theorem hor_one_two_le3 (a : BitVec 16) : ((a &&& 1#16) ||| 2#16).toNat ≤ 3 := by
  rcases bv16_eq_zero_or_one (and_one_le_one a) with h | h <;> (rw [h]; decide)

private theorem swarDecodeMag2x_pack {x0 x1 x2 x3 : BitVec 16} :
    swarDecodeMag2x (packFp16x4 x0 x1 x2 x3) =
      packFp16x4 (swarDecodeMag2xLane x0) (swarDecodeMag2xLane x1)
                 (swarDecodeMag2xLane x2) (swarDecodeMag2xLane x3) := by
  dsimp +zetaHave only [swarDecodeMag2x, swarDecodeMag2xLane]
  have hrep : swarRep16 = packFp16x4 1#16 1#16 1#16 1#16 := by decide
  have hc3 : 0x0003_0003_0003_0003#64 = packFp16x4 3#16 3#16 3#16 3#16 := by decide
  have hc2 : 0x0002_0002_0002_0002#64 = packFp16x4 2#16 2#16 2#16 2#16 := by decide
  rw [hrep, hc3, hc2]
  rw [packFp16x4_and]
  rw [packFp16x4_ushr_and_nat 1 (by omega) (by decide)]
  rw [packFp16x4_ushr_and_nat 2 (by omega) (by decide)]
  rw [packFp16x4_and]
  rw [swarMask16_pack (and_one_le_one _) (and_one_le_one _) (and_one_le_one _) (and_one_le_one _)]
  rw [packFp16x4_and]
  rw [swarMask16_pack
    (and_left_le (and_one_le_one _)) (and_left_le (and_one_le_one _))
    (and_left_le (and_one_le_one _)) (and_left_le (and_one_le_one _))]
  rw [packFp16x4_or]
  rw [packFp16x4_shl_nat 1 (by omega)
    (mul_pow_lt_65536 (hor_one_two_le3 x0) (by decide))
    (mul_pow_lt_65536 (hor_one_two_le3 x1) (by decide))
    (mul_pow_lt_65536 (hor_one_two_le3 x2) (by decide))
    (mul_pow_lt_65536 (hor_one_two_le3 x3) (by decide))]
  rw [packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]
  have hv_le6 : ∀ a : BitVec 16,
      (((a &&& 3#16) &&& ~~~swarMask16Lane ((a >>> 2#16) &&& 1#16)) |||
       ((((a &&& 1#16) ||| 2#16) <<< 1#16) &&& swarMask16Lane ((a >>> 2#16) &&& 1#16))).toNat ≤ 6 := by
    intro a
    rcases bv16_eq_zero_or_one (and_one_le_one (a >>> 2#16)) with h | h
    · rw [h]
      have hmask0 : swarMask16Lane 0#16 = 0#16 := by decide
      rw [hmask0]
      simp only [BitVec.and_zero, BitVec.or_zero]
      exact and_left_le (Nat.le_trans (and_const_le a 3#16) (by decide))
    · rw [h]
      have hmask1 : swarMask16Lane 1#16 = 0xFFFF#16 := by decide
      have hnot1 : ~~~(0xFFFF#16) = 0#16 := by decide
      rw [hmask1, hnot1]
      simp only [BitVec.and_zero, BitVec.zero_or]
      have h3 := hor_one_two_le3 a
      have hsh : (((a &&& 1#16) ||| 2#16) <<< 1#16).toNat ≤ 6 := by
        rw [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
        have h1 : (1#16).toNat = 1 := by decide
        rw [h1]
        rw [Nat.mod_eq_of_lt (by omega : ((a &&& 1#16) ||| 2#16).toNat * 2 ^ 1 < 2 ^ 16)]
        omega
      exact and_left_le hsh
  rw [packFp16x4_shl_nat 1 (by omega)
    (mul_pow_lt_65536 (hv_le6 x0) (by decide))
    (mul_pow_lt_65536 (hv_le6 x1) (by decide))
    (mul_pow_lt_65536 (hv_le6 x2) (by decide))
    (mul_pow_lt_65536 (hv_le6 x3) (by decide))]
  rw [packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]

private theorem swarDecodeMag2xLane_le_12 (n : BitVec 4) :
    (swarDecodeMag2xLane (n.zeroExtend 16)).toNat ≤ 12 := by
  have h : ∀ k : Fin (2 ^ 4), (swarDecodeMag2xLane ((BitVec.ofFin k).zeroExtend 16)).toNat ≤ 12 := by
    decide
  simpa using h n.toFin

/-! ### 2. MXFP4 Single-Lane Decomposition (`mxfp4_swar_lane_homomorphism`, Pure Kernel) -/

private def mxfp4SwarLane (nibble : BitVec 4) (scale : BitVec 8) : BitVec 16 :=
  let x : BitVec 16 := nibble.zeroExtend 16
  let mag2x : BitVec 16 := swarDecodeMag2xLane x
  let u16 : BitVec 16 := scale.zeroExtend 16
  let u64 : BitVec 64 := scale.zeroExtend 64
  let signs : BitVec 16 := (x &&& 8#16) <<< 12#16
  let mag : BitVec 16 := x &&& 7#16
  let nzBit : BitVec 16 := ((mag + 7#16) >>> 3#16) &&& 1#16
  let nzMask : BitVec 16 := swarMask16Lane nzBit
  let e : BitVec 16 := (x >>> 1#16) &&& 3#16
  let eNz : BitVec 16 := ((e + 3#16) >>> 2#16) &&& 1#16
  let f : BitVec 16 := x &&& eNz
  let p : BitVec 16 := e + u16
  let isNormOrOvf : BitVec 16 := swarMask16Lane (swarGe9Lane p 114#16)
  let isOvf : BitVec 16 := swarMask16Lane (swarGe9Lane p 144#16)
  let normExp : BitVec 16 := ((p + 0x018F#16) &&& 0x001F#16) <<< 10#16
  let normLanes : BitVec 16 := normExp ||| (f <<< 9#16)
  let inSubLBit : BitVec 64 :=
    (((u64 + 408#64) >>> 9#64) &&& 1#64) &&& (((625#64 - u64) >>> 9#64) &&& 1#64)
  let maskSubL : BitVec 16 := 0#16 - inSubLBit.truncate 16
  let shl : BitVec 16 := ((u64 - 104#64) &&& 15#64).truncate 16
  let subL : BitVec 16 := (mag2x <<< shl) &&& maskSubL
  let inSubRBit : BitVec 64 :=
    (((u64 + 412#64) >>> 9#64) &&& 1#64) &&& (((615#64 - u64) >>> 9#64) &&& 1#64)
  let maskSubR : BitVec 16 := 0#16 - inSubRBit.truncate 16
  let shr64 : BitVec 64 := ((103#64 - u64) &&& 3#64) + 1#64
  let shr : BitVec 16 := shr64.truncate 16
  let q : BitVec 16 := (mag2x >>> shr) &&& 0x000F#16
  let remMask : BitVec 16 := ((1#64 <<< shr64) - 1#64).truncate 16
  let halfVal : BitVec 64 := 1#64 <<< (shr64 - 1#64)
  let rem : BitVec 16 := mag2x &&& remMask
  let tieAdj : BitVec 16 := rem + (q &&& 1#16)
  let roundUp : BitVec 16 := ((tieAdj + (15#64 - halfVal).truncate 16) >>> 4#16) &&& 1#16
  let subR : BitVec 16 := (q + roundUp) &&& maskSubR
  let subLanes : BitVec 16 := subL ||| subR
  let finiteMag : BitVec 16 := (subLanes &&& (~~~isNormOrOvf)) ||| (normLanes &&& isNormOrOvf)
  let magOrInf : BitVec 16 := (finiteMag &&& (~~~isOvf)) ||| (0x7C00#16 &&& isOvf)
  let finiteOrInf : BitVec 16 := signs ||| (magOrInf &&& nzMask)
  let isNanBit : BitVec 64 := (u64 + 1#64) >>> 8#64
  let nanMask : BitVec 16 := 0#16 - isNanBit.truncate 16
  (finiteOrInf &&& (~~~nanMask)) ||| (0x7E00#16 &&& nanMask)

set_option maxRecDepth 65536 in
set_option maxHeartbeats 2000000 in
private theorem mxfp4_scale_props (scale : BitVec 8) :
    let u64 : BitVec 64 := scale.zeroExtend 64
    let inSubLBit : BitVec 64 :=
      (((u64 + 408#64) >>> 9#64) &&& 1#64) &&& (((625#64 - u64) >>> 9#64) &&& 1#64)
    let shl : BitVec 64 := (u64 - 104#64) &&& 15#64
    let inSubRBit : BitVec 64 :=
      (((u64 + 412#64) >>> 9#64) &&& 1#64) &&& (((615#64 - u64) >>> 9#64) &&& 1#64)
    let shr : BitVec 64 := ((103#64 - u64) &&& 3#64) + 1#64
    let halfVal : BitVec 64 := 1#64 <<< (shr - 1#64)
    let isNanBit : BitVec 64 := (u64 + 1#64) >>> 8#64
    (inSubLBit = 0#64 ∨ inSubLBit = 1#64) ∧
    (inSubLBit = 1#64 → shl.toNat ≤ 9) ∧
    (inSubRBit = 0#64 ∨ inSubRBit = 1#64) ∧
    (1 ≤ shr.toNat ∧ shr.toNat ≤ 4) ∧
    ((1#64 <<< shr) - 1#64) = (((1#64 <<< shr) - 1#64).truncate 16).zeroExtend 64 ∧
    (15#64 - halfVal) = ((15#64 - halfVal).truncate 16).zeroExtend 64 ∧
    ((15#64 - halfVal).truncate 16).toNat ≤ 15 ∧
    (isNanBit = 0#64 ∨ isNanBit = 1#64) := by
  have h : ∀ s : Fin (2 ^ 8),
      let u64 : BitVec 64 := (BitVec.ofFin s).zeroExtend 64
      let inSubLBit : BitVec 64 :=
        (((u64 + 408#64) >>> 9#64) &&& 1#64) &&& (((625#64 - u64) >>> 9#64) &&& 1#64)
      let shl : BitVec 64 := (u64 - 104#64) &&& 15#64
      let inSubRBit : BitVec 64 :=
        (((u64 + 412#64) >>> 9#64) &&& 1#64) &&& (((615#64 - u64) >>> 9#64) &&& 1#64)
      let shr : BitVec 64 := ((103#64 - u64) &&& 3#64) + 1#64
      let halfVal : BitVec 64 := 1#64 <<< (shr - 1#64)
      let isNanBit : BitVec 64 := (u64 + 1#64) >>> 8#64
      (inSubLBit = 0#64 ∨ inSubLBit = 1#64) ∧
      (inSubLBit = 1#64 → shl.toNat ≤ 9) ∧
      (inSubRBit = 0#64 ∨ inSubRBit = 1#64) ∧
      (1 ≤ shr.toNat ∧ shr.toNat ≤ 4) ∧
      ((1#64 <<< shr) - 1#64) = (((1#64 <<< shr) - 1#64).truncate 16).zeroExtend 64 ∧
      (15#64 - halfVal) = ((15#64 - halfVal).truncate 16).zeroExtend 64 ∧
      ((15#64 - halfVal).truncate 16).toNat ≤ 15 ∧
      (isNanBit = 0#64 ∨ isNanBit = 1#64) := by
    decide
  simpa using h scale.toFin

private theorem mxfp4SwarUnpack4_eq_pack (packed4 : BitVec 16) (scale : BitVec 8) :
    mxfp4SwarUnpack4 packed4 scale =
      packFp16x4
        (mxfp4SwarLane (packed4.truncate 4) scale)
        (mxfp4SwarLane ((packed4 >>> 4#16).truncate 4) scale)
        (mxfp4SwarLane ((packed4 >>> 8#16).truncate 4) scale)
        (mxfp4SwarLane ((packed4 >>> 12#16).truncate 4) scale) := by
  let n0 := packed4.truncate 4
  let n1 := (packed4 >>> 4#16).truncate 4
  let n2 := (packed4 >>> 8#16).truncate 4
  let n3 := (packed4 >>> 12#16).truncate 4
  have hx : swarSpread4 packed4 =
      packFp16x4 (n0.zeroExtend 16) (n1.zeroExtend 16) (n2.zeroExtend 16) (n3.zeroExtend 16) :=
    swarSpread4_eq_pack packed4
  have hsp := mxfp4_scale_props scale
  rcases hsp with ⟨hsubL_bit, hshl_le, hsubR_bit, ⟨hshr_lo, hshr_hi⟩, hrem_ext, hhalf_ext, hhalf_le, hnan_bit⟩
  have hmag0 := swarDecodeMag2xLane_le_12 n0
  have hmag1 := swarDecodeMag2xLane_le_12 n1
  have hmag2 := swarDecodeMag2xLane_le_12 n2
  have hmag3 := swarDecodeMag2xLane_le_12 n3
  have hle8 : ∀ x : BitVec 16, (x &&& 8#16).toNat ≤ 8 := fun x =>
    Nat.le_trans (and_const_le x 8#16) (by decide)
  have hle7 : ∀ x : BitVec 16, (x &&& 7#16).toNat ≤ 7 := fun x =>
    Nat.le_trans (and_const_le x 7#16) (by decide)
  have hle3 : ∀ x : BitVec 16, (x &&& 3#16).toNat ≤ 3 := fun x =>
    Nat.le_trans (and_const_le x 3#16) (by decide)
  have hle31 : ∀ x : BitVec 16, (x &&& 0x001F#16).toNat ≤ 31 := fun x =>
    Nat.le_trans (and_const_le x 0x001F#16) (by decide)
  have hle15 : ∀ x : BitVec 16, (x &&& 0x000F#16).toNat ≤ 15 := fun x =>
    Nat.le_trans (and_const_le x 0x000F#16) (by decide)
  have hu16 : (scale.zeroExtend 16).toNat ≤ 255 := by
    simp only [BitVec.zeroExtend, BitVec.toNat_setWidth]
    have := scale.isLt
    omega
  have hu64_eq : scale.zeroExtend 64 = (scale.zeroExtend 16).zeroExtend 64 := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.zeroExtend, BitVec.toNat_setWidth]
    have := scale.isLt
    omega
  dsimp +zetaHave only [mxfp4SwarUnpack4, mxfp4SwarLane]
  rw [hx, swarDecodeMag2x_pack]
  have hc8 : 0x0008_0008_0008_0008#64 = packFp16x4 8#16 8#16 8#16 8#16 := by decide
  have hc7 : 0x0007_0007_0007_0007#64 = packFp16x4 7#16 7#16 7#16 7#16 := by decide
  have hc3 : 0x0003_0003_0003_0003#64 = packFp16x4 3#16 3#16 3#16 3#16 := by decide
  have hc18f : 0x018F_018F_018F_018F#64 = packFp16x4 0x018F#16 0x018F#16 0x018F#16 0x018F#16 := by decide
  have hc1f : 0x001F_001F_001F_001F#64 = packFp16x4 0x001F#16 0x001F#16 0x001F#16 0x001F#16 := by decide
  have hcf : 0x000F_000F_000F_000F#64 = packFp16x4 0x000F#16 0x000F#16 0x000F#16 0x000F#16 := by decide
  have hc7c : 0x7C00_7C00_7C00_7C00#64 = packFp16x4 0x7C00#16 0x7C00#16 0x7C00#16 0x7C00#16 := by decide
  have hc7e : 0x7E00_7E00_7E00_7E00#64 = packFp16x4 0x7E00#16 0x7E00#16 0x7E00#16 0x7E00#16 := by decide
  have hrep : swarRep16 = packFp16x4 1#16 1#16 1#16 1#16 := by decide
  have hc114 : 114#64 = (114#16).zeroExtend 64 := by decide
  have hc144 : 144#64 = (144#16).zeroExtend 64 := by decide
  rw [hc8, hc7, hc3, hc18f, hc1f, hcf, hc7c, hc7e, hrep]
  -- signs
  rw [packFp16x4_and]
  rw [packFp16x4_shl_nat 12 (by omega)
    (mul_pow_lt_65536 (hle8 _) (by decide))
    (mul_pow_lt_65536 (hle8 _) (by decide))
    (mul_pow_lt_65536 (hle8 _) (by decide))
    (mul_pow_lt_65536 (hle8 _) (by decide))]
  -- mag, nzBit, nzMask
  rw [packFp16x4_and]
  rw [packFp16x4_add
    (add_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))
    (add_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))
    (add_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))
    (add_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))]
  rw [packFp16x4_ushr_and_nat 3 (by omega) (by decide)]
  rw [swarMask16_pack (and_one_le_one _) (and_one_le_one _) (and_one_le_one _) (and_one_le_one _)]
  -- e, eNz, f
  rw [packFp16x4_ushr_and_nat 1 (by omega) (by decide)]
  rw [packFp16x4_add
    (add_lt_65536 (hle3 _) (B := 3) (by decide) (by decide))
    (add_lt_65536 (hle3 _) (B := 3) (by decide) (by decide))
    (add_lt_65536 (hle3 _) (B := 3) (by decide) (by decide))
    (add_lt_65536 (hle3 _) (B := 3) (by decide) (by decide))]
  rw [packFp16x4_ushr_and_nat 2 (by omega) (by decide)]
  rw [packFp16x4_and]
  -- p, isNormOrOvf, isOvf
  rw [hu64_eq, swarBcast16_eq_pack]
  rw [packFp16x4_add
    (add_lt_65536 (hle3 _) hu16 (by decide))
    (add_lt_65536 (hle3 _) hu16 (by decide))
    (add_lt_65536 (hle3 _) hu16 (by decide))
    (add_lt_65536 (hle3 _) hu16 (by decide))]
  have hp_le : ∀ n : BitVec 4, (((n.zeroExtend 16) >>> 1#16 &&& 3#16) + scale.zeroExtend 16).toNat ≤ 258 := by
    intro n
    simp only [BitVec.toNat_add]
    have := hle3 ((n.zeroExtend 16) >>> 1#16)
    omega
  rw [hc114, swarGe9_pack (Nat.le_trans (hp_le n0) (by decide)) (Nat.le_trans (hp_le n1) (by decide))
    (Nat.le_trans (hp_le n2) (by decide)) (Nat.le_trans (hp_le n3) (by decide)) (by decide) (by decide)]
  rw [swarMask16_pack (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)
    (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)]
  rw [hc144, swarGe9_pack (Nat.le_trans (hp_le n0) (by decide)) (Nat.le_trans (hp_le n1) (by decide))
    (Nat.le_trans (hp_le n2) (by decide)) (Nat.le_trans (hp_le n3) (by decide)) (by decide) (by decide)]
  rw [swarMask16_pack (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)
    (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)]
  -- normExp, normLanes
  rw [packFp16x4_add
    (add_lt_65536 (hp_le n0) (B := 399) (by decide) (by decide))
    (add_lt_65536 (hp_le n1) (B := 399) (by decide) (by decide))
    (add_lt_65536 (hp_le n2) (B := 399) (by decide) (by decide))
    (add_lt_65536 (hp_le n3) (B := 399) (by decide) (by decide))]
  rw [packFp16x4_and]
  rw [packFp16x4_shl_nat 10 (by omega)
    (mul_pow_lt_65536 (hle31 _) (by decide))
    (mul_pow_lt_65536 (hle31 _) (by decide))
    (mul_pow_lt_65536 (hle31 _) (by decide))
    (mul_pow_lt_65536 (hle31 _) (by decide))]
  rw [packFp16x4_shl_nat 9 (by omega)
    (mul_pow_lt_65536 (and_right_le (and_one_le_one _)) (by decide))
    (mul_pow_lt_65536 (and_right_le (and_one_le_one _)) (by decide))
    (mul_pow_lt_65536 (and_right_le (and_one_le_one _)) (by decide))
    (mul_pow_lt_65536 (and_right_le (and_one_le_one _)) (by decide))]
  rw [packFp16x4_or]
  rw [← hu64_eq]
  -- subL
  have hsubL_eq :
      (packFp16x4 (swarDecodeMag2xLane (n0.zeroExtend 16)) (swarDecodeMag2xLane (n1.zeroExtend 16))
        (swarDecodeMag2xLane (n2.zeroExtend 16)) (swarDecodeMag2xLane (n3.zeroExtend 16)) <<<
          ((scale.zeroExtend 64 - 104#64) &&& 15#64)) &&&
        (0#64 - ((((scale.zeroExtend 64 + 408#64) >>> 9#64) &&& 1#64) &&&
          (((625#64 - scale.zeroExtend 64) >>> 9#64) &&& 1#64))) =
      packFp16x4
        ((swarDecodeMag2xLane (n0.zeroExtend 16) <<< ((scale.zeroExtend 64 - 104#64) &&& 15#64).truncate 16) &&&
          (0#16 - (((((scale.zeroExtend 64 + 408#64) >>> 9#64) &&& 1#64) &&&
            (((625#64 - scale.zeroExtend 64) >>> 9#64) &&& 1#64)).truncate 16)))
        ((swarDecodeMag2xLane (n1.zeroExtend 16) <<< ((scale.zeroExtend 64 - 104#64) &&& 15#64).truncate 16) &&&
          (0#16 - (((((scale.zeroExtend 64 + 408#64) >>> 9#64) &&& 1#64) &&&
            (((625#64 - scale.zeroExtend 64) >>> 9#64) &&& 1#64)).truncate 16)))
        ((swarDecodeMag2xLane (n2.zeroExtend 16) <<< ((scale.zeroExtend 64 - 104#64) &&& 15#64).truncate 16) &&&
          (0#16 - (((((scale.zeroExtend 64 + 408#64) >>> 9#64) &&& 1#64) &&&
            (((625#64 - scale.zeroExtend 64) >>> 9#64) &&& 1#64)).truncate 16)))
        ((swarDecodeMag2xLane (n3.zeroExtend 16) <<< ((scale.zeroExtend 64 - 104#64) &&& 15#64).truncate 16) &&&
          (0#16 - (((((scale.zeroExtend 64 + 408#64) >>> 9#64) &&& 1#64) &&&
            (((625#64 - scale.zeroExtend 64) >>> 9#64) &&& 1#64)).truncate 16))) := by
    rcases hsubL_bit with h0 | h1
    · rw [h0]
      have hz : 0#64 - 0#64 = 0#64 := by decide
      have hp0 : packFp16x4 0#16 0#16 0#16 0#16 = 0#64 := by decide
      simp [hz, hp0]
    · have hshl := hshl_le h1
      have hpow : 2 ^ (((scale.zeroExtend 64 - 104#64) &&& 15#64).toNat) ≤ 512 :=
        Nat.pow_le_pow_right (by omega) hshl
      rw [packFp16x4_shl (by omega)
        (Nat.lt_of_le_of_lt (Nat.mul_le_mul hmag0 hpow) (by decide))
        (Nat.lt_of_le_of_lt (Nat.mul_le_mul hmag1 hpow) (by decide))
        (Nat.lt_of_le_of_lt (Nat.mul_le_mul hmag2 hpow) (by decide))
        (Nat.lt_of_le_of_lt (Nat.mul_le_mul hmag3 hpow) (by decide))]
      rw [maskFromBit_eq_pack (Or.inr h1), packFp16x4_and]
  rw [hsubL_eq]
  -- subR
  rw [packFp16x4_ushr_and (by omega) (by
    have h2 : 2 ^ 12 ≤ 2 ^ (16 - (((103#64 - scale.zeroExtend 64) &&& 3#64) + 1#64).toNat) :=
      Nat.pow_le_pow_right (by omega) (by omega)
    have h15 : (0x000F#16).toNat = 15 := by decide
    omega)]
  rw [hrem_ext, swarBcast16_eq_pack, packFp16x4_and]
  rw [packFp16x4_and]
  rw [packFp16x4_add
    (add_lt_65536 (and_left_le hmag0) (and_one_le_one _) (by decide))
    (add_lt_65536 (and_left_le hmag1) (and_one_le_one _) (by decide))
    (add_lt_65536 (and_left_le hmag2) (and_one_le_one _) (by decide))
    (add_lt_65536 (and_left_le hmag3) (and_one_le_one _) (by decide))]
  rw [hhalf_ext, swarBcast16_eq_pack]
  have htie_le : ∀ (a b c : BitVec 16), a.toNat ≤ 12 → ((a &&& b) + (c &&& 1#16)).toNat ≤ 13 := by
    intro a b c ha
    simp only [BitVec.toNat_add]
    have h1 := and_left_le (y := b) ha
    have h2 := and_one_le_one c
    omega
  rw [packFp16x4_add
    (add_lt_65536 (htie_le _ _ _ hmag0) hhalf_le (by decide))
    (add_lt_65536 (htie_le _ _ _ hmag1) hhalf_le (by decide))
    (add_lt_65536 (htie_le _ _ _ hmag2) hhalf_le (by decide))
    (add_lt_65536 (htie_le _ _ _ hmag3) hhalf_le (by decide))]
  rw [packFp16x4_ushr_and_nat 4 (by omega) (by decide)]
  rw [packFp16x4_add
    (add_lt_65536 (hle15 _) (and_one_le_one _) (by decide))
    (add_lt_65536 (hle15 _) (and_one_le_one _) (by decide))
    (add_lt_65536 (hle15 _) (and_one_le_one _) (by decide))
    (add_lt_65536 (hle15 _) (and_one_le_one _) (by decide))]
  rw [maskFromBit_eq_pack hsubR_bit, packFp16x4_and]
  -- subLanes, finiteMag, magOrInf, finiteOrInf, nanMask
  rw [packFp16x4_or]
  rw [packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]
  rw [packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]
  rw [packFp16x4_and, packFp16x4_or]
  rw [maskFromBit_eq_pack hnan_bit, packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]
  simp only [zeroExtend64_truncate16]
  rfl

/-! ### 3. NVFP4 Single-Lane Decomposition (`nvfp4_swar_lane_homomorphism`, Pure Kernel) -/

private def swarMul4BitLane (mag2x : BitVec 16) (sig4 : BitVec 64) : BitVec 16 :=
  let m0 : BitVec 16 := 0#16 - (sig4 &&& 1#64).truncate 16
  let m1 : BitVec 16 := 0#16 - ((sig4 >>> 1#64) &&& 1#64).truncate 16
  let m2 : BitVec 16 := 0#16 - ((sig4 >>> 2#64) &&& 1#64).truncate 16
  let m3 : BitVec 16 := 0#16 - ((sig4 >>> 3#64) &&& 1#64).truncate 16
  (mag2x &&& m0) + ((mag2x <<< 1#16) &&& m1) + ((mag2x <<< 2#16) &&& m2) + ((mag2x <<< 3#16) &&& m3)

private theorem bit64_and_one (x : BitVec 64) : (x &&& 1#64) = 0#64 ∨ (x &&& 1#64) = 1#64 := by
  have hle : (x &&& 1#64).toNat ≤ 1 := by
    simp only [BitVec.toNat_and, BitVec.toNat_ofNat]
    exact Nat.le_trans Nat.and_le_right (by decide)
  rcases (show (x &&& 1#64).toNat = 0 ∨ (x &&& 1#64).toNat = 1 by omega) with h | h
  · left; apply BitVec.eq_of_toNat_eq; exact h
  · right; apply BitVec.eq_of_toNat_eq; exact h

private theorem swarMul4Bit_pack {a0 a1 a2 a3 : BitVec 16} (sig4 : BitVec 64)
    (h0 : a0.toNat ≤ 12) (h1 : a1.toNat ≤ 12) (h2 : a2.toNat ≤ 12) (h3 : a3.toNat ≤ 12) :
    swarMul4Bit (packFp16x4 a0 a1 a2 a3) sig4 =
      packFp16x4 (swarMul4BitLane a0 sig4) (swarMul4BitLane a1 sig4)
                 (swarMul4BitLane a2 sig4) (swarMul4BitLane a3 sig4) := by
  dsimp +zetaHave only [swarMul4Bit, swarMul4BitLane]
  rw [maskFromBit_eq_pack (bit64_and_one sig4)]
  rw [maskFromBit_eq_pack (bit64_and_one (sig4 >>> 1#64))]
  rw [maskFromBit_eq_pack (bit64_and_one (sig4 >>> 2#64))]
  rw [maskFromBit_eq_pack (bit64_and_one (sig4 >>> 3#64))]
  rw [packFp16x4_shl_nat 1 (by omega) (by omega) (by omega) (by omega) (by omega)]
  rw [packFp16x4_shl_nat 2 (by omega) (by omega) (by omega) (by omega) (by omega)]
  rw [packFp16x4_shl_nat 3 (by omega) (by omega) (by omega) (by omega) (by omega)]
  rw [packFp16x4_and, packFp16x4_and, packFp16x4_and, packFp16x4_and]
  have hs1 : ∀ a : BitVec 16, a.toNat ≤ 12 → (a <<< 1#16).toNat ≤ 24 := fun a ha => by
    rw [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
    have h : (1#16).toNat = 1 := by decide
    rw [h, Nat.mod_eq_of_lt (by omega : a.toNat * 2 ^ 1 < 2 ^ 16)]; omega
  have hs2 : ∀ a : BitVec 16, a.toNat ≤ 12 → (a <<< 2#16).toNat ≤ 48 := fun a ha => by
    rw [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
    have h : (2#16).toNat = 2 := by decide
    rw [h, Nat.mod_eq_of_lt (by omega : a.toNat * 2 ^ 2 < 2 ^ 16)]; omega
  have hs3 : ∀ a : BitVec 16, a.toNat ≤ 12 → (a <<< 3#16).toNat ≤ 96 := fun a ha => by
    rw [BitVec.shiftLeft_eq', BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
    have h : (3#16).toNat = 3 := by decide
    rw [h, Nat.mod_eq_of_lt (by omega : a.toNat * 2 ^ 3 < 2 ^ 16)]; omega
  rw [packFp16x4_add
    (add_lt_65536 (and_left_le h0) (and_left_le (hs1 a0 h0)) (by decide))
    (add_lt_65536 (and_left_le h1) (and_left_le (hs1 a1 h1)) (by decide))
    (add_lt_65536 (and_left_le h2) (and_left_le (hs1 a2 h2)) (by decide))
    (add_lt_65536 (and_left_le h3) (and_left_le (hs1 a3 h3)) (by decide))]
  have hsum2 : ∀ (a m0 m1 : BitVec 16), a.toNat ≤ 12 →
      ((a &&& m0) + ((a <<< 1#16) &&& m1)).toNat ≤ 36 := fun a m0 m1 ha => by
    simp only [BitVec.toNat_add]
    have h1 := and_left_le (y := m0) ha
    have h2 := and_left_le (y := m1) (hs1 a ha)
    omega
  rw [packFp16x4_add
    (add_lt_65536 (hsum2 a0 _ _ h0) (and_left_le (hs2 a0 h0)) (by decide))
    (add_lt_65536 (hsum2 a1 _ _ h1) (and_left_le (hs2 a1 h1)) (by decide))
    (add_lt_65536 (hsum2 a2 _ _ h2) (and_left_le (hs2 a2 h2)) (by decide))
    (add_lt_65536 (hsum2 a3 _ _ h3) (and_left_le (hs2 a3 h3)) (by decide))]
  have hsum3 : ∀ (a m0 m1 m2 : BitVec 16), a.toNat ≤ 12 →
      (((a &&& m0) + ((a <<< 1#16) &&& m1)) + ((a <<< 2#16) &&& m2)).toNat ≤ 84 := fun a m0 m1 m2 ha => by
    rw [BitVec.toNat_add]
    have h1 := hsum2 a m0 m1 ha
    have h2 := and_left_le (y := m2) (hs2 a ha)
    omega
  rw [packFp16x4_add
    (add_lt_65536 (hsum3 a0 _ _ _ h0) (and_left_le (hs3 a0 h0)) (by decide))
    (add_lt_65536 (hsum3 a1 _ _ _ h1) (and_left_le (hs3 a1 h1)) (by decide))
    (add_lt_65536 (hsum3 a2 _ _ _ h2) (and_left_le (hs3 a2 h2)) (by decide))
    (add_lt_65536 (hsum3 a3 _ _ _ h3) (and_left_le (hs3 a3 h3)) (by decide))]

private def nvfp4SwarLane (nibble : BitVec 4) (scale : BitVec 8) : BitVec 16 :=
  let x : BitVec 16 := nibble.zeroExtend 16
  let mag2x : BitVec 16 := swarDecodeMag2xLane x
  let u64 : BitVec 64 := scale.zeroExtend 64
  let sScaleBit : BitVec 64 := (u64 >>> 7#64) &&& 1#64
  let signsElem : BitVec 16 := (x &&& 8#16) <<< 12#16
  let signsScale : BitVec 16 := (sScaleBit <<< 15#64).truncate 16
  let signsOut : BitVec 16 := signsElem ^^^ signsScale
  let absSc : BitVec 64 := u64 &&& 0x7F#64
  let eSc : BitVec 64 := (absSc >>> 3#64) &&& 0x0F#64
  let mSc : BitVec 64 := absSc &&& 0x07#64
  let eScNzBit : BitVec 64 := (eSc + 15#64) >>> 4#64
  let sig4 : BitVec 64 := mSc ||| (eScNzBit <<< 3#64)
  let eScEff : BitVec 64 := eSc + (1#64 - eScNzBit)
  let prod : BitVec 16 := swarMul4BitLane mag2x sig4
  let ge16Bit : BitVec 16 := swarGe9Lane prod 16#16
  let mGe16 : BitVec 16 := swarMask16Lane ge16Bit
  let p1 : BitVec 16 := (prod &&& mGe16) ||| ((prod <<< 4#16) &&& (~~~mGe16))
  let msb1 : BitVec 16 := ge16Bit <<< 2#16
  let ge64Bit : BitVec 16 := swarGe9Lane p1 64#16
  let mGe64 : BitVec 16 := swarMask16Lane ge64Bit
  let p2 : BitVec 16 := (p1 &&& mGe64) ||| ((p1 <<< 2#16) &&& (~~~mGe64))
  let msb2 : BitVec 16 := msb1 ||| (ge64Bit <<< 1#16)
  let ge128Bit : BitVec 16 := swarGe9Lane p2 128#16
  let mGe128 : BitVec 16 := swarMask16Lane ge128Bit
  let p3 : BitVec 16 := (p2 &&& mGe128) ||| ((p2 <<< 1#16) &&& (~~~mGe128))
  let msb : BitVec 16 := msb2 ||| ge128Bit
  let mant10 : BitVec 16 := (p3 <<< 3#16) &&& 0x03FF#16
  let fp16Exp : BitVec 16 := ((eScEff + 4#64).truncate 16 + msb) <<< 10#16
  let mag : BitVec 16 := x &&& 7#16
  let elemNzBit : BitVec 16 := ((mag + 7#16) >>> 3#16) &&& 1#16
  let scNzBit : BitVec 64 := (absSc + 127#64) >>> 7#64
  let activeMask : BitVec 16 := swarMask16Lane (elemNzBit &&& scNzBit.truncate 16)
  let finiteLanes : BitVec 16 := signsOut ||| ((fp16Exp ||| mant10) &&& activeMask)
  let isNanBit : BitVec 64 := (absSc + 1#64) >>> 7#64
  let nanMask : BitVec 16 := 0#16 - isNanBit.truncate 16
  (finiteLanes &&& (~~~nanMask)) ||| (0x7E00#16 &&& nanMask)

set_option maxRecDepth 65536 in
set_option maxHeartbeats 2000000 in
private theorem nvfp4_scale_props (scale : BitVec 8) :
    let u64 : BitVec 64 := scale.zeroExtend 64
    let sScaleBit : BitVec 64 := (u64 >>> 7#64) &&& 1#64
    let absSc : BitVec 64 := u64 &&& 0x7F#64
    let eSc : BitVec 64 := (absSc >>> 3#64) &&& 0x0F#64
    let eScNzBit : BitVec 64 := (eSc + 15#64) >>> 4#64
    let eScEff : BitVec 64 := eSc + (1#64 - eScNzBit)
    let scNzBit : BitVec 64 := (absSc + 127#64) >>> 7#64
    let isNanBit : BitVec 64 := (absSc + 1#64) >>> 7#64
    (sScaleBit <<< 15#64) = ((sScaleBit <<< 15#64).truncate 16).zeroExtend 64 ∧
    (eScEff + 4#64) = ((eScEff + 4#64).truncate 16).zeroExtend 64 ∧
    ((eScEff + 4#64).truncate 16).toNat ≤ 19 ∧
    scNzBit = (scNzBit.truncate 16).zeroExtend 64 ∧
    (scNzBit.truncate 16).toNat ≤ 1 ∧
    (isNanBit = 0#64 ∨ isNanBit = 1#64) := by
  have h : ∀ s : Fin (2 ^ 8),
      let u64 : BitVec 64 := (BitVec.ofFin s).zeroExtend 64
      let sScaleBit : BitVec 64 := (u64 >>> 7#64) &&& 1#64
      let absSc : BitVec 64 := u64 &&& 0x7F#64
      let eSc : BitVec 64 := (absSc >>> 3#64) &&& 0x0F#64
      let eScNzBit : BitVec 64 := (eSc + 15#64) >>> 4#64
      let eScEff : BitVec 64 := eSc + (1#64 - eScNzBit)
      let scNzBit : BitVec 64 := (absSc + 127#64) >>> 7#64
      let isNanBit : BitVec 64 := (absSc + 1#64) >>> 7#64
      (sScaleBit <<< 15#64) = ((sScaleBit <<< 15#64).truncate 16).zeroExtend 64 ∧
      (eScEff + 4#64) = ((eScEff + 4#64).truncate 16).zeroExtend 64 ∧
      ((eScEff + 4#64).truncate 16).toNat ≤ 19 ∧
      scNzBit = (scNzBit.truncate 16).zeroExtend 64 ∧
      (scNzBit.truncate 16).toNat ≤ 1 ∧
      (isNanBit = 0#64 ∨ isNanBit = 1#64) := by
    decide
  simpa using h scale.toFin

set_option maxRecDepth 65536 in
set_option maxHeartbeats 2000000 in
private theorem nvfp4_lane_bounds :
    ∀ (n : Fin (2 ^ 4)) (s : Fin (2 ^ 8)),
      let u64 : BitVec 64 := (BitVec.ofFin s).zeroExtend 64
      let absSc : BitVec 64 := u64 &&& 0x7F#64
      let eSc : BitVec 64 := (absSc >>> 3#64) &&& 0x0F#64
      let mSc : BitVec 64 := absSc &&& 0x07#64
      let eScNzBit : BitVec 64 := (eSc + 15#64) >>> 4#64
      let sig4 : BitVec 64 := mSc ||| (eScNzBit <<< 3#64)
      let prod := swarMul4BitLane (swarDecodeMag2xLane ((BitVec.ofFin n).zeroExtend 16)) sig4
      let ge16Bit := swarGe9Lane prod 16#16
      let mGe16 := swarMask16Lane ge16Bit
      let p1 := (prod &&& mGe16) ||| ((prod <<< 4#16) &&& (~~~mGe16))
      let ge64Bit := swarGe9Lane p1 64#16
      let mGe64 := swarMask16Lane ge64Bit
      let p2 := (p1 &&& mGe64) ||| ((p1 <<< 2#16) &&& (~~~mGe64))
      let ge128Bit := swarGe9Lane p2 128#16
      let mGe128 := swarMask16Lane ge128Bit
      let p3 := (p2 &&& mGe128) ||| ((p2 <<< 1#16) &&& (~~~mGe128))
      let msb := ((ge16Bit <<< 2#16) ||| (ge64Bit <<< 1#16)) ||| ge128Bit
      prod.toNat ≤ 180 ∧ p1.toNat ≤ 240 ∧ p2.toNat ≤ 252 ∧ p3.toNat ≤ 254 ∧ msb.toNat ≤ 7 := by
  decide

private theorem nvfp4SwarUnpack4_eq_pack (packed4 : BitVec 16) (scale : BitVec 8) :
    nvfp4SwarUnpack4 packed4 scale =
      packFp16x4
        (nvfp4SwarLane (packed4.truncate 4) scale)
        (nvfp4SwarLane ((packed4 >>> 4#16).truncate 4) scale)
        (nvfp4SwarLane ((packed4 >>> 8#16).truncate 4) scale)
        (nvfp4SwarLane ((packed4 >>> 12#16).truncate 4) scale) := by
  let n0 := packed4.truncate 4
  let n1 := (packed4 >>> 4#16).truncate 4
  let n2 := (packed4 >>> 8#16).truncate 4
  let n3 := (packed4 >>> 12#16).truncate 4
  have hx : swarSpread4 packed4 =
      packFp16x4 (n0.zeroExtend 16) (n1.zeroExtend 16) (n2.zeroExtend 16) (n3.zeroExtend 16) :=
    swarSpread4_eq_pack packed4
  have hsp := nvfp4_scale_props scale
  rcases hsp with ⟨hssc_ext, heff_ext, heff_le, hscnz_ext, hscnz_le, hnan_bit⟩
  have hb0 := nvfp4_lane_bounds n0.toFin scale.toFin
  have hb1 := nvfp4_lane_bounds n1.toFin scale.toFin
  have hb2 := nvfp4_lane_bounds n2.toFin scale.toFin
  have hb3 := nvfp4_lane_bounds n3.toFin scale.toFin
  simp only [BitVec.ofFin_toFin] at hb0 hb1 hb2 hb3
  rcases hb0 with ⟨hpr0, hp1_0, hp2_0, hp3_0, hmsb0⟩
  rcases hb1 with ⟨hpr1, hp1_1, hp2_1, hp3_1, hmsb1⟩
  rcases hb2 with ⟨hpr2, hp1_2, hp2_2, hp3_2, hmsb2⟩
  rcases hb3 with ⟨hpr3, hp1_3, hp2_3, hp3_3, hmsb3⟩
  have hmag0 := swarDecodeMag2xLane_le_12 n0
  have hmag1 := swarDecodeMag2xLane_le_12 n1
  have hmag2 := swarDecodeMag2xLane_le_12 n2
  have hmag3 := swarDecodeMag2xLane_le_12 n3
  have hle8 : ∀ x : BitVec 16, (x &&& 8#16).toNat ≤ 8 := fun x =>
    Nat.le_trans (and_const_le x 8#16) (by decide)
  have hle7 : ∀ x : BitVec 16, (x &&& 7#16).toNat ≤ 7 := fun x =>
    Nat.le_trans (and_const_le x 7#16) (by decide)
  dsimp +zetaHave only [nvfp4SwarUnpack4, nvfp4SwarLane]
  rw [hx, swarDecodeMag2x_pack]
  have hc8 : 0x0008_0008_0008_0008#64 = packFp16x4 8#16 8#16 8#16 8#16 := by decide
  have hc7 : 0x0007_0007_0007_0007#64 = packFp16x4 7#16 7#16 7#16 7#16 := by decide
  have hc3ff : 0x03FF_03FF_03FF_03FF#64 = packFp16x4 0x03FF#16 0x03FF#16 0x03FF#16 0x03FF#16 := by decide
  have hc7e : 0x7E00_7E00_7E00_7E00#64 = packFp16x4 0x7E00#16 0x7E00#16 0x7E00#16 0x7E00#16 := by decide
  have hrep : swarRep16 = packFp16x4 1#16 1#16 1#16 1#16 := by decide
  have hc16 : 16#64 = (16#16).zeroExtend 64 := by decide
  have hc64 : 64#64 = (64#16).zeroExtend 64 := by decide
  have hc128 : 128#64 = (128#16).zeroExtend 64 := by decide
  rw [hc8, hc7, hc3ff, hc7e, hrep]
  -- signsElem, signsScale, signsOut
  rw [packFp16x4_and]
  rw [packFp16x4_shl_nat 12 (by omega)
    (mul_pow_lt_65536 (hle8 _) (by decide))
    (mul_pow_lt_65536 (hle8 _) (by decide))
    (mul_pow_lt_65536 (hle8 _) (by decide))
    (mul_pow_lt_65536 (hle8 _) (by decide))]
  rw [hssc_ext, swarBcast16_eq_pack, packFp16x4_xor]
  -- prod
  rw [swarMul4Bit_pack _ hmag0 hmag1 hmag2 hmag3]
  -- ge16Bit, mGe16, p1, msb1
  rw [hc16, swarGe9_pack (by omega) (by omega) (by omega) (by omega) (by decide) (by decide)]
  rw [swarMask16_pack (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)
    (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)]
  rw [packFp16x4_shl_nat 4 (by omega)
    (mul_pow_lt_65536 hpr0 (by decide)) (mul_pow_lt_65536 hpr1 (by decide))
    (mul_pow_lt_65536 hpr2 (by decide)) (mul_pow_lt_65536 hpr3 (by decide))]
  rw [packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]
  rw [packFp16x4_shl_nat 2 (by omega)
    (mul_pow_lt_65536 (swarGe9Lane_le_one _ _) (by decide))
    (mul_pow_lt_65536 (swarGe9Lane_le_one _ _) (by decide))
    (mul_pow_lt_65536 (swarGe9Lane_le_one _ _) (by decide))
    (mul_pow_lt_65536 (swarGe9Lane_le_one _ _) (by decide))]
  -- ge64Bit, mGe64, p2, msb2
  rw [hc64, swarGe9_pack (by omega) (by omega) (by omega) (by omega) (by decide) (by decide)]
  rw [swarMask16_pack (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)
    (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)]
  rw [packFp16x4_shl_nat 2 (by omega)
    (mul_pow_lt_65536 hp1_0 (by decide)) (mul_pow_lt_65536 hp1_1 (by decide))
    (mul_pow_lt_65536 hp1_2 (by decide)) (mul_pow_lt_65536 hp1_3 (by decide))]
  rw [packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]
  rw [packFp16x4_shl_nat 1 (by omega)
    (mul_pow_lt_65536 (swarGe9Lane_le_one _ _) (by decide))
    (mul_pow_lt_65536 (swarGe9Lane_le_one _ _) (by decide))
    (mul_pow_lt_65536 (swarGe9Lane_le_one _ _) (by decide))
    (mul_pow_lt_65536 (swarGe9Lane_le_one _ _) (by decide))]
  rw [packFp16x4_or]
  -- ge128Bit, mGe128, p3, msb
  rw [hc128, swarGe9_pack (by omega) (by omega) (by omega) (by omega) (by decide) (by decide)]
  rw [swarMask16_pack (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)
    (swarGe9Lane_le_one _ _) (swarGe9Lane_le_one _ _)]
  rw [packFp16x4_shl_nat 1 (by omega)
    (mul_pow_lt_65536 hp2_0 (by decide)) (mul_pow_lt_65536 hp2_1 (by decide))
    (mul_pow_lt_65536 hp2_2 (by decide)) (mul_pow_lt_65536 hp2_3 (by decide))]
  rw [packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]
  rw [packFp16x4_or]
  -- mant10
  rw [packFp16x4_shl_nat 3 (by omega)
    (mul_pow_lt_65536 hp3_0 (by decide)) (mul_pow_lt_65536 hp3_1 (by decide))
    (mul_pow_lt_65536 hp3_2 (by decide)) (mul_pow_lt_65536 hp3_3 (by decide))]
  rw [packFp16x4_and]
  -- fp16Exp
  rw [heff_ext, swarBcast16_eq_pack]
  rw [packFp16x4_add
    (add_lt_65536 heff_le hmsb0 (by decide)) (add_lt_65536 heff_le hmsb1 (by decide))
    (add_lt_65536 heff_le hmsb2 (by decide)) (add_lt_65536 heff_le hmsb3 (by decide))]
  rw [packFp16x4_shl_nat 10 (by omega)
    (by simp only [BitVec.toNat_add]; omega)
    (by simp only [BitVec.toNat_add]; omega)
    (by simp only [BitVec.toNat_add]; omega)
    (by simp only [BitVec.toNat_add]; omega)]
  -- mag, elemNzBit, scNzBit, activeMask
  rw [packFp16x4_and]
  rw [packFp16x4_add
    (add_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))
    (add_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))
    (add_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))
    (add_lt_65536 (hle7 _) (B := 7) (by decide) (by decide))]
  rw [packFp16x4_ushr_and_nat 3 (by omega) (by decide)]
  rw [hscnz_ext, swarBcast16_eq_pack, packFp16x4_and]
  rw [swarMask16_pack
    (and_left_le (and_one_le_one _)) (and_left_le (and_one_le_one _))
    (and_left_le (and_one_le_one _)) (and_left_le (and_one_le_one _))]
  -- finiteLanes, nanMask
  rw [packFp16x4_or, packFp16x4_and, packFp16x4_or]
  rw [maskFromBit_eq_pack hnan_bit, packFp16x4_not, packFp16x4_and, packFp16x4_and, packFp16x4_or]
  simp only [zeroExtend64_truncate16]
  rfl

/-! ### 4. Compositional Pure-Kernel Lemmas (SWAR 4-Lane Homomorphism + Scalar RNE Identity) -/

set_option maxRecDepth 65536 in
set_option maxHeartbeats 2000000 in
private theorem mxfp4_swar_lane0_fin :
    ∀ (n : Fin (2 ^ 4)) (s : Fin (2 ^ 8)),
      (mxfp4SwarUnpack4 ((BitVec.ofFin n).zeroExtend 16) (BitVec.ofFin s)).truncate 16 =
      mxfp4ToFp16 (BitVec.ofFin n) (BitVec.ofFin s) := by
  decide

/-- Scalar lane-0 identity for `MXFP4` (`BitVec 4 × BitVec 8` exhaustive pure-kernel `decide`). -/
theorem mxfp4_swar_lane0_eq (nibble : BitVec 4) (scale : BitVec 8) :
    (mxfp4SwarUnpack4 (nibble.zeroExtend 16) scale).truncate 16 = mxfp4ToFp16 nibble scale := by
  simpa using mxfp4_swar_lane0_fin nibble.toFin scale.toFin

private theorem zeroExtend16_truncate4 (n : BitVec 4) : (n.zeroExtend 16).truncate 4 = n := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [BitVec.truncate, BitVec.zeroExtend, hi]

/-- Pure 64-bit SWAR 4-lane homomorphism for `mxfp4SwarUnpack4`: proves zero cross-lane carry/borrow
    across all `16,777,216` `(packed4, scale)` states via algebraic `packFp16x4` decomposition. -/
theorem mxfp4_swar_lane_homomorphism (packed4 : BitVec 16) (scale : BitVec 8) :
    mxfp4SwarUnpack4 packed4 scale =
      packFp16x4
        ((mxfp4SwarUnpack4 ((packed4.truncate 4).zeroExtend 16) scale).truncate 16)
        ((mxfp4SwarUnpack4 (((packed4 >>> 4#16).truncate 4).zeroExtend 16) scale).truncate 16)
        ((mxfp4SwarUnpack4 (((packed4 >>> 8#16).truncate 4).zeroExtend 16) scale).truncate 16)
        ((mxfp4SwarUnpack4 (((packed4 >>> 12#16).truncate 4).zeroExtend 16) scale).truncate 16) := by
  simp only [mxfp4SwarUnpack4_eq_pack, packFp16x4_lane0, zeroExtend16_truncate4]

/-- **Main Theorem A (`MXFP4` Universal 4-Lane Bit-Identity)**:
    For every 16-bit 4-nibble vector `packed4` and every 8-bit `E8M0` scale `scale`,
    the zero-LUT, zero-branch 64-bit SWAR circuit produces the exact bit-identical 64-bit word
    as four independent IEEE-754 RNE scalar reference evaluations. -/
theorem mxfp4_swar_unpack4_universal_bit_identity
    (packed4 : BitVec 16) (scale : BitVec 8) :
    mxfp4SwarUnpack4 packed4 scale = mxfp4RefUnpack4 packed4 scale := by
  rw [mxfp4_swar_lane_homomorphism]
  simp only [mxfp4RefUnpack4, mxfp4_swar_lane0_eq]

set_option maxRecDepth 65536 in
set_option maxHeartbeats 2000000 in
private theorem nvfp4_swar_lane0_fin :
    ∀ (n : Fin (2 ^ 4)) (s : Fin (2 ^ 8)),
      (nvfp4SwarUnpack4 ((BitVec.ofFin n).zeroExtend 16) (BitVec.ofFin s)).truncate 16 =
      nvfp4ToFp16 (BitVec.ofFin n) (BitVec.ofFin s) := by
  decide

/-- Scalar lane-0 identity for `NVFP4` (`BitVec 4 × BitVec 8` exhaustive pure-kernel `decide`). -/
theorem nvfp4_swar_lane0_eq (nibble : BitVec 4) (scale : BitVec 8) :
    (nvfp4SwarUnpack4 (nibble.zeroExtend 16) scale).truncate 16 = nvfp4ToFp16 nibble scale := by
  simpa using nvfp4_swar_lane0_fin nibble.toFin scale.toFin

/-- Pure 64-bit SWAR 4-lane homomorphism for `nvfp4SwarUnpack4`: proves zero cross-lane carry/borrow
    across all `16,777,216` `(packed4, scale)` states via algebraic `packFp16x4` decomposition. -/
theorem nvfp4_swar_lane_homomorphism (packed4 : BitVec 16) (scale : BitVec 8) :
    nvfp4SwarUnpack4 packed4 scale =
      packFp16x4
        ((nvfp4SwarUnpack4 ((packed4.truncate 4).zeroExtend 16) scale).truncate 16)
        ((nvfp4SwarUnpack4 (((packed4 >>> 4#16).truncate 4).zeroExtend 16) scale).truncate 16)
        ((nvfp4SwarUnpack4 (((packed4 >>> 8#16).truncate 4).zeroExtend 16) scale).truncate 16)
        ((nvfp4SwarUnpack4 (((packed4 >>> 12#16).truncate 4).zeroExtend 16) scale).truncate 16) := by
  simp only [nvfp4SwarUnpack4_eq_pack, packFp16x4_lane0, zeroExtend16_truncate4]

/-- **Main Theorem B (`NVFP4` Universal 4-Lane Bit-Identity)**:
    For every 16-bit 4-nibble vector `packed4` and every 8-bit `FP8-E4M3` scale `scale`,
    the zero-LUT, zero-branch 64-bit SWAR circuit produces the exact bit-identical 64-bit word
    as four independent IEEE-754 RNE scalar reference evaluations. -/
theorem nvfp4_swar_unpack4_universal_bit_identity
    (packed4 : BitVec 16) (scale : BitVec 8) :
    nvfp4SwarUnpack4 packed4 scale = nvfp4RefUnpack4 packed4 scale := by
  rw [nvfp4_swar_lane_homomorphism]
  simp only [nvfp4RefUnpack4, nvfp4_swar_lane0_eq]

/-! ### 5. Exact IEEE-754 & OCP MX v1.0 Corner-Case Invariants -/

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

/-! ### 6. Three Constructive Production-Bug Falsifier Theorems (`decide` Pure-Kernel Witnesses) -/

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

/-- **Bug 3 Falsifier (Unmasked SWAR Cross-Lane Carry Contamination Flips Adjacent Sign Bit)** -/
theorem bug3_unmasked_swar_cross_lane_carry_flips_sign :
    naiveUnmaskedSwarUnpack4 0x2222#16 127#8 = mxfp4SwarUnpack4 0x2222#16 127#8 ∧
    (((mxfp4SwarUnpack4 0x0021#16 112#8) >>> 31#64) &&& 1#64) = 0#64 ∧
    (((naiveUnmaskedSwarUnpack4 0x0022#16 112#8) >>> 31#64) &&& 1#64) = 0#64 ∧
    (((naiveUnmaskedSwarUnpack4 0x0021#16 112#8) >>> 31#64) &&& 1#64) = 1#64 ∧
    naiveUnmaskedSwarUnpack4 0x0021#16 112#8 ≠ mxfp4SwarUnpack4 0x0021#16 112#8 := by
  decide

/-! ### 7. Kernel Axiom Audit (`#print axioms` Across All 14 Lemmas & Theorems) -/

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
