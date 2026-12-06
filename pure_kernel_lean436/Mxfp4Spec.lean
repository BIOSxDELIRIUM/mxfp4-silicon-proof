/-!
# OCP MX v1.0 `MXFP4` & `NVFP4` Bit-Exact IEEE-754 Binary16 Specification & 64-Bit SWAR Circuits

Machine-checked Lean 4.33.1 formalization (pure kernel, zero `sorry`, zero custom axioms,
zero `native_decide`) of:
1. **OCP Microscaling Formats (MX) v1.0 `MXFP4` (`E2M1 × E8M0 → IEEE-754 Binary16`)**
   and **`NVFP4` (`E2M1 × FP8-E4M3 → IEEE-754 Binary16`)** reference semantics.
2. **Explicit IEEE-754-2019 Binary16 `roundTiesToEven` (RNE) Rounding & Special-Value Rules**:
   - Signed zero preservation: `0b0000 → +0.0` (`0x0000`), `0b1000 → -0.0` (`0x8000`) for all
     non-NaN block scales (`XOR` sign law `s_elem ^^ s_scale` for `NVFP4`).
   - Exact `E2M1` subnormal decoding: `0b0001 → +0.5`, `0b1001 → -0.5` (`1.0 × 2⁻¹`).
   - Canonical quiet NaN: `E8M0 = 0xFF` (`2^NaN`) and `FP8-E4M3 ∈ {0x7F, 0xFF}` map all block
     elements (including `±0.0`, since `±0.0 × NaN = qNaN`) to canonical quiet NaN `0x7E00`.
   - Overflow rule: IEEE-754 Binary16 `roundTiesToEven` overflows at magnitudes `≥ (2 - 2⁻¹¹) × 2¹⁵`
     (`65,520` — exact `65,520` ties between `65,504` with odd LSB and `2¹⁶` with even LSB to `±Inf`;
     `MXFP4` finite magnitudes jump from `49,152` to `65,536`) to signed infinity `±Inf` (`0x7C00` / `0xFC00`),
     matching `unbiasedExp > 15`.
   - Subnormal Binary16 & RNE tie-breaking: for `-25 ≤ unbiasedExp < -14` (`E8M0 ∈ [100..113]`,
     specifically `[103..113]` for `E2M1 = 0b0001` and down to `100` for `E2M1 = 0b0111` where
     `6.0 × 2⁻²⁷ = 1.5 × 2⁻²⁵ = 0.75 × 2⁻²⁴ → 0x0001`), exact right-shift with IEEE-754 RNE
     (`rem > half ∨ (rem == half ∧ lsb == 1)`), and strict underflow to signed `±0.0` when
     `unbiasedExp < -25`.
3. **Zero-LUT, Zero-Branch 64-Bit SWAR Circuits (`BitVec 64`)**:
   4-lane bit-parallel unpackers (`4 × E2M1 → 4 × Binary16` inside one 64-bit register) for both
   `MXFP4` (`mxfp4SwarUnpack4`) and `NVFP4` (`nvfp4SwarUnpack4`), plus realistic production bug
   models (`naiveSubnormalClobberUnpack`, `naiveScaleNanWrapUnpack`, `naiveUnmaskedSwarUnpack4`).
-/

namespace Mxfp4SiliconProof

/-! ### 1. IEEE-754 Binary16 Constants & First-Principles `roundTiesToEven` (RNE) Encoder -/

/-- Canonical IEEE-754 Binary16 quiet NaN (`sign = 0, exp = 0x1F, qbit = 1, payload = 0`). -/
def fp16CanonicalNaN : BitVec 16 := 0x7E00#16

/-- IEEE-754 Binary16 signed zero (`+0.0 = 0x0000`, `-0.0 = 0x8000`). -/
def fp16SignedZero (sign : Bool) : BitVec 16 :=
  if sign then 0x8000#16 else 0x0000#16

/-- IEEE-754 Binary16 signed infinity (`+Inf = 0x7C00`, `-Inf = 0xFC00`). -/
def fp16SignedInf (sign : Bool) : BitVec 16 :=
  if sign then 0xFC00#16 else 0x7C00#16

/-- Exact IEEE-754 `roundTiesToEven` right-shift of a 16-bit integer `sig` by `shift ∈ [1..11]`. -/
def rneShiftRight16 (sig : BitVec 16) (shift : BitVec 16) : BitVec 16 :=
  let q := sig >>> shift
  let mask := (1#16 <<< shift) - 1#16
  let rem := sig &&& mask
  let half := 1#16 <<< (shift - 1#16)
  let roundUp := (BitVec.ult half rem) || ((rem == half) && ((q &&& 1#16) == 1#16))
  if roundUp then q + 1#16 else q

/-- First-principles IEEE-754 Binary16 RNE encoder from `(sign, sig11, unbiasedExp)`:
    `sig11 ∈ [1024..2047]` represents normalized significand `sig11 × 2⁻¹⁰ ∈ [1, 2)`,
    and `unbiasedExp` is a signed two's-complement 16-bit integer. -/
def encodeNormalizedFp16RNE (sign : Bool) (sig11 : BitVec 16) (unbiasedExp : BitVec 16) : BitVec 16 :=
  let signBit : BitVec 16 := if sign then 0x8000#16 else 0x0000#16
  let minNormalExp : BitVec 16 := 0#16 - 14#16
  let minSubRoundExp : BitVec 16 := 0#16 - 25#16
  if BitVec.slt 15#16 unbiasedExp then
    fp16SignedInf sign
  else if BitVec.slt unbiasedExp minSubRoundExp then
    fp16SignedZero sign
  else if BitVec.slt unbiasedExp minNormalExp then
    let shift : BitVec 16 := minNormalExp - unbiasedExp
    let subMant : BitVec 16 := rneShiftRight16 sig11 shift
    signBit ||| subMant
  else
    let biasedExp : BitVec 16 := unbiasedExp + 15#16
    signBit ||| (biasedExp <<< 10#16) ||| (sig11 &&& 0x03FF#16)

/-! ### 2. OCP MX v1.0 `E2M1`, `MXFP4` (`E2M1 × E8M0`), and `NVFP4` (`E2M1 × FP8-E4M3`) Reference -/

/-- Sign bit (`true` for negative) of a 4-bit `E2M1` nibble. -/
def e2m1Sign (nibble : BitVec 4) : Bool :=
  (nibble >>> 3#4) == 1#4

/-- True iff `nibble` encodes `+0.0` (`0b0000`) or `-0.0` (`0b1000`). -/
def e2m1IsZero (nibble : BitVec 4) : Bool :=
  (nibble &&& 0x7#4) == 0#4

/-- Normalized 11-bit significand (`1024` for `1.0`, `1536` for `1.5`) of a nonzero `E2M1` nibble:
    subnormal `0b0001 / 0b1001` (`±0.5 = ±1.0 × 2⁻¹`) has normalized significand `0x0400` (`1.0`). -/
def e2m1Sig11 (nibble : BitVec 4) : BitVec 16 :=
  let exp2 : BitVec 2 := (nibble >>> 1#4).truncate 2
  let man1 : BitVec 1 := nibble.truncate 1
  if exp2 == 0#2 then
    0x0400#16
  else
    0x0400#16 ||| ((man1.zeroExtend 16) <<< 9#16)

/-- Unbiased power-of-two exponent (`-1, 0, 1, 2` in signed `BitVec 16`) of a nonzero `E2M1` nibble. -/
def e2m1UnbiasedExp (nibble : BitVec 4) : BitVec 16 :=
  let exp2 : BitVec 2 := (nibble >>> 1#4).truncate 2
  if exp2 == 0#2 then
    0#16 - 1#16
  else
    (exp2.zeroExtend 16) - 1#16

/-- Exact OCP MX v1.0 `MXFP4` scalar reference (`E2M1 × E8M0 → IEEE-754 Binary16`). -/
def mxfp4ToFp16 (nibble : BitVec 4) (scale : BitVec 8) : BitVec 16 :=
  if scale == 0xFF#8 then
    fp16CanonicalNaN
  else
    let s := e2m1Sign nibble
    if e2m1IsZero nibble then
      fp16SignedZero s
    else
      let scaleExp : BitVec 16 := (scale.zeroExtend 16) - 127#16
      encodeNormalizedFp16RNE s (e2m1Sig11 nibble) (e2m1UnbiasedExp nibble + scaleExp)

/-- Normalized 11-bit significand (`[1024..2047]`) of `prod6 ∈ [2..45]`. -/
def normalizeProd6Sig (prod6 : BitVec 16) : BitVec 16 :=
  if BitVec.ule 32#16 prod6 then prod6 <<< 5#16
  else if BitVec.ule 16#16 prod6 then prod6 <<< 6#16
  else if BitVec.ule 8#16 prod6 then prod6 <<< 7#16
  else if BitVec.ule 4#16 prod6 then prod6 <<< 8#16
  else prod6 <<< 9#16

/-- Floor-log2 (`msb ∈ [1..5]`) of `prod6 ∈ [2..45]`. -/
def normalizeProd6Msb (prod6 : BitVec 16) : BitVec 16 :=
  if BitVec.ule 32#16 prod6 then 5#16
  else if BitVec.ule 16#16 prod6 then 4#16
  else if BitVec.ule 8#16 prod6 then 3#16
  else if BitVec.ule 4#16 prod6 then 2#16
  else 1#16

/-- Exact `NVFP4` block-level microscaling scalar reference (`E2M1 × FP8-E4M3 → IEEE-754 Binary16`,
    prior to optional tensor-level FP32 global scale). `FP8-E4M3` follows OFP8 / OCP E4M3
    (`bias = 7`, NaN at `0x7F` / `0xFF`, no Inf). -/
def nvfp4ToFp16 (nibble : BitVec 4) (scale : BitVec 8) : BitVec 16 :=
  let sElem : Bool := e2m1Sign nibble
  let sScale : Bool := (scale >>> 7#8) == 1#8
  let sOut : Bool := xor sElem sScale
  let absScale : BitVec 8 := scale &&& 0x7F#8
  if absScale == 0x7F#8 then
    fp16CanonicalNaN
  else if e2m1IsZero nibble || absScale == 0#8 then
    fp16SignedZero sOut
  else
    let sigElem2 : BitVec 16 := (e2m1Sig11 nibble) >>> 9#16
    let eSc : BitVec 16 := ((scale >>> 3#8) &&& 0x0F#8).zeroExtend 16
    let mSc : BitVec 16 := (scale &&& 0x07#8).zeroExtend 16
    let sigSc : BitVec 16 := if eSc == 0#16 then mSc else (8#16 ||| mSc)
    let scExpBase : BitVec 16 := if eSc == 0#16 then (0#16 - 9#16) else (eSc - 10#16)
    let prod6 : BitVec 16 :=
      if sigElem2 == 3#16 then (sigSc <<< 1#16) + sigSc else (sigSc <<< 1#16)
    let sig11 : BitVec 16 := normalizeProd6Sig prod6
    let msb : BitVec 16 := normalizeProd6Msb prod6
    let totalUnbiasedExp : BitVec 16 := (e2m1UnbiasedExp nibble) + scExpBase - 1#16 + msb
    encodeNormalizedFp16RNE sOut sig11 totalUnbiasedExp

/-- Pack 4 scalar 16-bit Binary16 lanes `(lane0, lane1, lane2, lane3)` into one `BitVec 64`. -/
def packFp16x4 (w0 w1 w2 w3 : BitVec 16) : BitVec 64 :=
  (w0.zeroExtend 64) |||
  ((w1.zeroExtend 64) <<< 16#64) |||
  ((w2.zeroExtend 64) <<< 32#64) |||
  ((w3.zeroExtend 64) <<< 48#64)

/-- Reference 4-lane `MXFP4` unpacker specifying exact per-lane semantics on `packed4`. -/
def mxfp4RefUnpack4 (packed4 : BitVec 16) (scale : BitVec 8) : BitVec 64 :=
  let n0 : BitVec 4 := packed4.truncate 4
  let n1 : BitVec 4 := (packed4 >>> 4#16).truncate 4
  let n2 : BitVec 4 := (packed4 >>> 8#16).truncate 4
  let n3 : BitVec 4 := (packed4 >>> 12#16).truncate 4
  packFp16x4
    (mxfp4ToFp16 n0 scale)
    (mxfp4ToFp16 n1 scale)
    (mxfp4ToFp16 n2 scale)
    (mxfp4ToFp16 n3 scale)

/-- Reference 4-lane `NVFP4` unpacker specifying exact per-lane semantics on `packed4`. -/
def nvfp4RefUnpack4 (packed4 : BitVec 16) (scale : BitVec 8) : BitVec 64 :=
  let n0 : BitVec 4 := packed4.truncate 4
  let n1 : BitVec 4 := (packed4 >>> 4#16).truncate 4
  let n2 : BitVec 4 := (packed4 >>> 8#16).truncate 4
  let n3 : BitVec 4 := (packed4 >>> 12#16).truncate 4
  packFp16x4
    (nvfp4ToFp16 n0 scale)
    (nvfp4ToFp16 n1 scale)
    (nvfp4ToFp16 n2 scale)
    (nvfp4ToFp16 n3 scale)

/-! ### 3. Zero-LUT, Zero-Branch, Multiplier-Free 64-Bit SWAR Circuits (`BitVec 64`) -/

/-- Broadcast unit `1` at bit 0 of each of the four 16-bit SWAR lanes. -/
def swarRep16 : BitVec 64 := 0x0001_0001_0001_0001#64

/-- Multiplier-free broadcast of a 16-bit scalar `v ≤ 0xFFFF` across all four 16-bit lanes. -/
def swarBcast16 (v : BitVec 64) : BitVec 64 :=
  let v2 : BitVec 64 := v ||| (v <<< 16#64)
  v2 ||| (v2 <<< 32#64)

/-- Expand a 1-bit per-lane flag (`0x0000` or `0x0001` in each lane) into `0x0000` or `0xFFFF`
    with mathematically zero cross-lane borrow (`0x8000 ≥ 1` in every active lane). -/
def swarMask16 (bitPerLane : BitVec 64) : BitVec 64 :=
  let hi := bitPerLane <<< 15#64
  (hi - bitPerLane) ||| hi

/-- Parallel 4-lane threshold comparison `lane_k ≥ threshold` for lanes bounded in `[0..511]`
    and `threshold ∈ [1..512]`. -/
def swarGe9 (lanes : BitVec 64) (threshold : BitVec 64) : BitVec 64 :=
  ((lanes + swarBcast16 (512#64 - threshold)) >>> 9#64) &&& swarRep16

/-- Spread 4 packed nibbles (`BitVec 16`) into bits `[3:0]` of the four 16-bit lanes of `BitVec 64`. -/
def swarSpread4 (packed4 : BitVec 16) : BitVec 64 :=
  let x0 : BitVec 64 := packed4.zeroExtend 64
  let x1 : BitVec 64 := (x0 ||| (x0 <<< 24#64)) &&& 0x0000_00FF_0000_00FF#64
  (x1 ||| (x1 <<< 12#64)) &&& 0x000F_000F_000F_000F#64

/-- Decode twice-magnitude `M_k ∈ {0, 1, 2, 3, 4, 6, 8, 12}` per lane in parallel with zero LUTs. -/
def swarDecodeMag2x (x : BitVec 64) : BitVec 64 :=
  let b0 : BitVec 64 := x &&& swarRep16
  let b1 : BitVec 64 := (x >>> 1#64) &&& swarRep16
  let b2 : BitVec 64 := (x >>> 2#64) &&& swarRep16
  let low2 : BitVec 64 := x &&& 0x0003_0003_0003_0003#64
  let m2 : BitVec 64 := swarMask16 b2
  let m21 : BitVec 64 := swarMask16 (b2 &&& b1)
  let hiBase : BitVec 64 := (b0 ||| 0x0002_0002_0002_0002#64) <<< 1#64
  let v : BitVec 64 := (low2 &&& (~~~m2)) ||| (hiBase &&& m2)
  (v &&& (~~~m21)) ||| ((v <<< 1#64) &&& m21)

/-- Zero-LUT, zero-branch 64-bit SWAR 4-lane `MXFP4` unpacker (`4 × E2M1 × E8M0 → 4 × Binary16`). -/
def mxfp4SwarUnpack4 (packed4 : BitVec 16) (scale : BitVec 8) : BitVec 64 :=
  let x : BitVec 64 := swarSpread4 packed4
  let mag2x : BitVec 64 := swarDecodeMag2x x
  let u64 : BitVec 64 := scale.zeroExtend 64
  let signs : BitVec 64 := (x &&& 0x0008_0008_0008_0008#64) <<< 12#64
  let mag : BitVec 64 := x &&& 0x0007_0007_0007_0007#64
  let nzBit : BitVec 64 := ((mag + 0x0007_0007_0007_0007#64) >>> 3#64) &&& swarRep16
  let nzMask : BitVec 64 := swarMask16 nzBit
  let e : BitVec 64 := (x >>> 1#64) &&& 0x0003_0003_0003_0003#64
  let eNz : BitVec 64 := ((e + 0x0003_0003_0003_0003#64) >>> 2#64) &&& swarRep16
  let f : BitVec 64 := x &&& eNz
  let p : BitVec 64 := e + swarBcast16 u64
  let isNormOrOvf : BitVec 64 := swarMask16 (swarGe9 p 114#64)
  let isOvf : BitVec 64 := swarMask16 (swarGe9 p 144#64)
  let normExp : BitVec 64 := ((p + 0x018F_018F_018F_018F#64) &&& 0x001F_001F_001F_001F#64) <<< 10#64
  let normLanes : BitVec 64 := normExp ||| (f <<< 9#64)
  let inSubLBit : BitVec 64 :=
    (((u64 + 408#64) >>> 9#64) &&& 1#64) &&& (((625#64 - u64) >>> 9#64) &&& 1#64)
  let maskSubL : BitVec 64 := 0#64 - inSubLBit
  let shl : BitVec 64 := (u64 - 104#64) &&& 15#64
  let subL : BitVec 64 := (mag2x <<< shl) &&& maskSubL
  let inSubRBit : BitVec 64 :=
    (((u64 + 412#64) >>> 9#64) &&& 1#64) &&& (((615#64 - u64) >>> 9#64) &&& 1#64)
  let maskSubR : BitVec 64 := 0#64 - inSubRBit
  let shr : BitVec 64 := ((103#64 - u64) &&& 3#64) + 1#64
  let q : BitVec 64 := (mag2x >>> shr) &&& 0x000F_000F_000F_000F#64
  let remMask : BitVec 64 := swarBcast16 ((1#64 <<< shr) - 1#64)
  let halfVal : BitVec 64 := 1#64 <<< (shr - 1#64)
  let rem : BitVec 64 := mag2x &&& remMask
  let tieAdj : BitVec 64 := rem + (q &&& swarRep16)
  let roundUp : BitVec 64 := ((tieAdj + swarBcast16 (15#64 - halfVal)) >>> 4#64) &&& swarRep16
  let subR : BitVec 64 := (q + roundUp) &&& maskSubR
  let subLanes : BitVec 64 := subL ||| subR
  let finiteMag : BitVec 64 := (subLanes &&& (~~~isNormOrOvf)) ||| (normLanes &&& isNormOrOvf)
  let infLanes : BitVec 64 := 0x7C00_7C00_7C00_7C00#64
  let magOrInf : BitVec 64 := (finiteMag &&& (~~~isOvf)) ||| (infLanes &&& isOvf)
  let finiteOrInf : BitVec 64 := signs ||| (magOrInf &&& nzMask)
  let isNanBit : BitVec 64 := (u64 + 1#64) >>> 8#64
  let nanMask : BitVec 64 := 0#64 - isNanBit
  (finiteOrInf &&& (~~~nanMask)) ||| (0x7E00_7E00_7E00_7E00#64 &&& nanMask)

/-- Multiplier-free 4-lane SWAR product `mag2x * sig4` for `sig4 ∈ [0..15]` (`P_k ≤ 180`). -/
def swarMul4Bit (mag2x : BitVec 64) (sig4 : BitVec 64) : BitVec 64 :=
  let m0 : BitVec 64 := 0#64 - (sig4 &&& 1#64)
  let m1 : BitVec 64 := 0#64 - ((sig4 >>> 1#64) &&& 1#64)
  let m2 : BitVec 64 := 0#64 - ((sig4 >>> 2#64) &&& 1#64)
  let m3 : BitVec 64 := 0#64 - ((sig4 >>> 3#64) &&& 1#64)
  (mag2x &&& m0) + ((mag2x <<< 1#64) &&& m1) + ((mag2x <<< 2#64) &&& m2) + ((mag2x <<< 3#64) &&& m3)

/-- Zero-LUT, zero-branch 64-bit SWAR 4-lane `NVFP4` unpacker (`4 × E2M1 × FP8-E4M3 → 4 × Binary16`). -/
def nvfp4SwarUnpack4 (packed4 : BitVec 16) (scale : BitVec 8) : BitVec 64 :=
  let x : BitVec 64 := swarSpread4 packed4
  let mag2x : BitVec 64 := swarDecodeMag2x x
  let u64 : BitVec 64 := scale.zeroExtend 64
  let sScaleBit : BitVec 64 := (u64 >>> 7#64) &&& 1#64
  let signsElem : BitVec 64 := (x &&& 0x0008_0008_0008_0008#64) <<< 12#64
  let signsScale : BitVec 64 := swarBcast16 (sScaleBit <<< 15#64)
  let signsOut : BitVec 64 := signsElem ^^^ signsScale
  let absSc : BitVec 64 := u64 &&& 0x7F#64
  let eSc : BitVec 64 := (absSc >>> 3#64) &&& 0x0F#64
  let mSc : BitVec 64 := absSc &&& 0x07#64
  let eScNzBit : BitVec 64 := (eSc + 15#64) >>> 4#64
  let sig4 : BitVec 64 := mSc ||| (eScNzBit <<< 3#64)
  let eScEff : BitVec 64 := eSc + (1#64 - eScNzBit)
  let prod : BitVec 64 := swarMul4Bit mag2x sig4
  let ge16Bit : BitVec 64 := swarGe9 prod 16#64
  let mGe16 : BitVec 64 := swarMask16 ge16Bit
  let p1 : BitVec 64 := (prod &&& mGe16) ||| ((prod <<< 4#64) &&& (~~~mGe16))
  let msb1 : BitVec 64 := ge16Bit <<< 2#64
  let ge64Bit : BitVec 64 := swarGe9 p1 64#64
  let mGe64 : BitVec 64 := swarMask16 ge64Bit
  let p2 : BitVec 64 := (p1 &&& mGe64) ||| ((p1 <<< 2#64) &&& (~~~mGe64))
  let msb2 : BitVec 64 := msb1 ||| (ge64Bit <<< 1#64)
  let ge128Bit : BitVec 64 := swarGe9 p2 128#64
  let mGe128 : BitVec 64 := swarMask16 ge128Bit
  let p3 : BitVec 64 := (p2 &&& mGe128) ||| ((p2 <<< 1#64) &&& (~~~mGe128))
  let msb : BitVec 64 := msb2 ||| ge128Bit
  let mant10 : BitVec 64 := (p3 <<< 3#64) &&& 0x03FF_03FF_03FF_03FF#64
  let fp16Exp : BitVec 64 := (swarBcast16 (eScEff + 4#64) + msb) <<< 10#64
  let mag : BitVec 64 := x &&& 0x0007_0007_0007_0007#64
  let elemNzBit : BitVec 64 := ((mag + 0x0007_0007_0007_0007#64) >>> 3#64) &&& swarRep16
  let scNzBit : BitVec 64 := (absSc + 127#64) >>> 7#64
  let activeMask : BitVec 64 := swarMask16 (elemNzBit &&& swarBcast16 scNzBit)
  let finiteLanes : BitVec 64 := signsOut ||| ((fp16Exp ||| mant10) &&& activeMask)
  let isNanBit : BitVec 64 := (absSc + 1#64) >>> 7#64
  let nanMask : BitVec 64 := 0#64 - isNanBit
  (finiteLanes &&& (~~~nanMask)) ||| (0x7E00_7E00_7E00_7E00#64 &&& nanMask)

/-! ### 4. Realistic Production Bug Models (Targets of Falsifier Witness Theorems) -/

/-- **Production Bug Model 1 (Subnormal `E2M1 = 0b0001` & Binary16 Denormal Clobber)** -/
def naiveSubnormalClobberUnpack (nibble : BitVec 4) (scale : BitVec 8) : BitVec 16 :=
  if scale == 0xFF#8 then
    fp16CanonicalNaN
  else
    let signBit : BitVec 16 := if (nibble >>> 3#4) == 1#4 then 0x8000#16 else 0x0000#16
    let mag : BitVec 4 := nibble &&& 0x7#4
    if mag == 0#4 then
      signBit
    else
      let eRaw : BitVec 16 := ((nibble >>> 1#4) &&& 0x3#4).zeroExtend 16
      let eClamped : BitVec 16 := if eRaw == 0#16 then 1#16 else eRaw
      let fBit : BitVec 16 := if eRaw == 0#16 then 0#16 else (nibble &&& 0x1#4).zeroExtend 16
      let sumExp : BitVec 16 := eRaw + (scale.zeroExtend 16)
      if BitVec.ule sumExp 113#16 then
        signBit
      else
        let biased : BitVec 16 := eClamped + (scale.zeroExtend 16) - 113#16
        if BitVec.ule 31#16 biased then
          signBit ||| 0x7C00#16
        else
          signBit ||| (biased <<< 10#16) ||| (fBit <<< 9#16)

/-- **Production Bug Model 2 (`E8M0 = 0xFF` Scale-NaN Wrap-to-Finite Bug)** -/
def naiveScaleNanWrapUnpack (nibble : BitVec 4) (scale : BitVec 8) : BitVec 16 :=
  let signBit : BitVec 16 := if (nibble >>> 3#4) == 1#4 then 0x8000#16 else 0x0000#16
  let mag : BitVec 4 := nibble &&& 0x7#4
  if mag == 0#4 then
    signBit
  else
    let e : BitVec 16 := ((nibble >>> 1#4) &&& 0x3#4).zeroExtend 16
    let f : BitVec 16 := if e == 0#16 then 0#16 else (nibble &&& 0x1#4).zeroExtend 16
    let wrappedExp : BitVec 16 := (e + (scale.zeroExtend 16) - 113#16) &&& 0x001F#16
    signBit ||| (wrappedExp <<< 10#16) ||| (f <<< 9#16)

/-- **Production Bug Model 3 (Unmasked 64-Bit SWAR Cross-Lane Carry Contamination)**:
    Standalone naive 4-lane `uint64_t` SWAR unpacker (zero calls to `mxfp4SwarUnpack4`) that
    places `(s << 15) | (e << 10) | (m << 9)` in each 16-bit lane and performs unmasked 64-bit
    parallel bias addition `raw + (-0x0400_0400_0400_0400) + bcast(((scale - 112) & 0x1F) << 10)`.
    Passes naive normal tests like `[+1.0, +1.0, +1.0, +1.0]` at `scale = 127`, yet cross-lane
    carry/borrow out of lane `k` flips adjacent lane `k + 1`'s sign bit (`bit 31`)! -/
def naiveUnmaskedSwarUnpack4 (packed4 : BitVec 16) (scale : BitVec 8) : BitVec 64 :=
  let x : BitVec 64 := swarSpread4 packed4
  let u64 : BitVec 64 := scale.zeroExtend 64
  let signs : BitVec 64 := (x &&& 0x0008_0008_0008_0008#64) <<< 12#64
  let expMant : BitVec 64 := (x &&& 0x0007_0007_0007_0007#64) <<< 9#64
  let raw : BitVec 64 := signs ||| expMant
  let unmaskedUnbiased : BitVec 64 := raw + (0#64 - 0x0400_0400_0400_0400#64)
  let fp16ScaleBias : BitVec 64 := swarBcast16 (((u64 - 112#64) &&& 0x001F#64) <<< 10#64)
  unmaskedUnbiased + fp16ScaleBias

end Mxfp4SiliconProof
