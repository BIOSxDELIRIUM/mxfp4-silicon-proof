import Lean.Data.Json
import Mlx0325PatchProof

/-!
Executable bridge between the patch model and the M5 measurements of the shipped
and the patched build. It also writes one line for each input where a measured
path differs from the reference.
-/
open Lean Mlx0325 Mxfp4SiliconProof

private def columns : Array String :=
  #["scale", "nibble", "ref_float16", "ref_float32",
    "cpu_float16", "gpu_float16", "cpu_float32", "gpu_float32"]

private def hex (digits w : Nat) : String :=
  let ds := Nat.toDigits 16 w
  "0x" ++ String.ofList (List.replicate (digits - ds.length) '0' ++ ds)

/-- The exact value of an input as text: twice the E2M1 magnitude times a power of two. -/
private def exactText (n : BitVec 4) (s : BitVec 8) : String :=
  let twice := #[0, 1, 2, 3, 4, 6, 8, 12][n.toNat % 8]!
  s!"{if n.toNat ≥ 8 then "-" else "+"}{twice}*2^{(s.toNat : Int) - 128}"

private def mxfp4Rows (matrix : Json) : Except String (Array Json) := do
  unless (← matrix.getObjValAs? (Array String) "mxfp4_columns") == columns do
    throw "unexpected mxfp4 columns"
  let rows ← (← matrix.getObjVal? "mxfp4_rows").getArr?
  unless rows.size == 4096 do throw s!"expected 4096 rows, got {rows.size}"
  return rows

private def checkRow (build : String) (row : Json) (model : Array Nat) : Except String Unit := do
  let cells ← row.getArr?
  unless cells.size == columns.size do throw s!"{build}: wrong row length"
  for c in [:columns.size] do
    let actual ← cells[c]!.getNat?
    unless actual == model[c]! do
      throw s!"{build} scale {model[0]!}, nibble {model[1]!}, {columns[c]!}: measured {actual}, model {model[c]!}"

/-- Compare both mxfp4 matrices with the model. Returns the lines of the fault table. -/
private def checkMxfp4 (stock patched : Json) : Except String (Array String) := do
  let stockRows ← mxfp4Rows stock
  let patchedRows ← mxfp4Rows patched
  let mut cpu := #[]
  let mut gpu := #[]
  for i in [:4096] do
    let n := BitVec.ofNat 4 (i % 16)
    let s := BitVec.ofNat 8 (i / 16)
    let ref16 := mxfp4ToFp16 n s
    let model (cpu16 : BitVec 16) : Array Nat :=
      #[s.toNat, n.toNat, ref16.toNat, (refF32 n s).toNat, cpu16.toNat,
        (f32ToF16 (gpuF32 n s)).toNat, (refF32 n s).toNat, (gpuF32 n s).toNat]
    checkRow "stock" stockRows[i]! (model (cpuF16 n s))
    checkRow "patched" patchedRows[i]! (model (patchedF16 n s))
    unless patchedF16 n s == ref16 do throw s!"model: patched differs at scale {s.toNat}, nibble {n.toNat}"
    if cpuF16 n s != ref16 then
      let kind := match cpuFault n s with
        | .zeroToNaN => "zero_to_nan" | .halfOverflow => "early_overflow"
        | .underflow => "subnormal_to_zero" | _ => "other"
      cpu := cpu.push <| "\t".intercalate ["cpu_float16", toString s.toNat, toString n.toNat,
        exactText n s, kind, hex 4 ref16.toNat, hex 4 (cpuF16 n s).toNat, hex 4 (patchedF16 n s).toNat]
    if gpuF32 n s != refF32 n s then
      let kind := if (refF32 n s &&& 0x7fffffff).toNat < 0x00800000
        then "subnormal_to_zero" else "normal_to_zero"
      gpu := gpu.push <| "\t".intercalate ["gpu_float32", toString s.toNat, toString n.toNat,
        exactText n s, kind, hex 8 (refF32 n s).toNat, hex 8 (gpuF32 n s).toNat, hex 8 (gpuF32 n s).toNat]
  unless cpu.size == 244 && gpu.size == 16 do
    throw s!"expected 244 CPU and 16 GPU faults, got {cpu.size} and {gpu.size}"
  return cpu ++ gpu

/-- Polynomial hash of the 65,536 mxfp8 words of a model, as `verify_mlx_fp_dequantize.py` computes it. -/
private def fingerprint (model : BitVec 8 → BitVec 8 → BitVec 16) : Nat := Id.run do
  let mut h := 0
  for i in [:65536] do
    h := (h * 1000003 + (model (BitVec.ofNat 8 (i % 256)) (BitVec.ofNat 8 (i / 256))).toNat) % ((1 <<< 61) - 1)
  return h

private def measuredFingerprint (matrix : Json) (key : String) : Except String Nat := do
  (← (← matrix.getObjVal? "mxfp8_float16_fingerprint").getObjVal? key).getNat?

/--
All 65,536 mxfp8 words of the oracle and of both builds hash to the model values, with every NaN
as 0x7e00. The states where the shipped model differs from the patched model are the measured faults.
-/
private def checkMxfp8 (stock patched : Json) : Except String Nat := do
  let shipped := fingerprint mxfp8CpuF16
  let fixed := fingerprint mxfp8PatchedF16
  for (name, matrix, cpu) in [("stock", stock, shipped), ("patched", patched, fixed)] do
    for (key, want) in [("ref", fixed), ("cpu", cpu), ("gpu", fixed)] do
      let actual ← measuredFingerprint matrix key
      unless actual == want do
        throw s!"{name} mxfp8 float16 fingerprint {key}: measured {actual}, model {want}"
  let measured ← (← stock.getObjVal? "mxfp8_cpu_float16_mismatches").getArr?
  let after ← (← patched.getObjVal? "mxfp8_cpu_float16_mismatches").getArr?
  unless after.size == 0 do throw s!"patched build reports {after.size} mxfp8 mismatches"
  let mut next := 0
  for i in [:65536] do
    let e := BitVec.ofNat 8 (i % 256)
    let s := BitVec.ofNat 8 (i / 256)
    let got := mxfp8CpuF16 e s
    let want := mxfp8PatchedF16 e s
    if got != want then
      let some entry := measured[next]? | throw s!"model fault at scale {s.toNat}, element {e.toNat} was not measured"
      let cells ← (← entry.getArr?).mapM (·.getNat?)
      unless cells == #[s.toNat, e.toNat, want.toNat, got.toNat] do
        throw s!"scale {s.toNat}, element {e.toNat}: model {want.toNat} {got.toNat}, measured {cells}"
      next := next + 1
  unless next == measured.size do throw s!"{measured.size - next} measured mxfp8 faults are not in the model"
  return next

/-- Magnitude of a finite binary16 word in units of 2^-149. -/
private def halfUnits (w : Nat) : Nat :=
  let exp := (w >>> 10) % 32
  (if exp == 0 then w % 1024 else w % 1024 + 1024) <<< (max exp 1 + 124)

/-- Magnitude of a finite binary32 word in units of 2^-149. -/
private def singleUnits (x : Nat) : Nat :=
  let exp := (x >>> 23) % 256
  (if exp == 0 then x % 8388608 else x % 8388608 + 8388608) <<< (max exp 1 - 1)

/-- `f16ToF32` keeps the sign and the exact magnitude of every binary16 word. A NaN becomes 0x7fc00000. -/
private def wideningFailures : Nat := Id.run do
  let mut bad := 0
  for w in [:65536] do
    let x := (f16ToF32 (BitVec.ofNat 16 w)).toNat
    let mag := w % 32768
    let ok :=
      if mag > 0x7c00 then x == 0x7fc00000
      else if mag == 0x7c00 then x == (w >>> 15) <<< 31 + 0x7f800000
      else x >>> 31 == w >>> 15 && (x >>> 23) % 256 < 255 && singleUnits x == halfUnits w
    if !ok then bad := bad + 1
  return bad

def main (args : List String) : IO Unit := do
  let stockPath :: patchedPath :: rest := args
    | throw (IO.userError "usage: stock.json patched.json [fault-table.tsv]")
  let stock ← IO.ofExcept <| Json.parse (← IO.FS.readFile stockPath)
  let patched ← IO.ofExcept <| Json.parse (← IO.FS.readFile patchedPath)
  let table ← IO.ofExcept (checkMxfp4 stock patched)
  IO.println "mxfp4: 4096/4096 rows and all eight columns agree for the stock and the patched build."
  IO.println "mxfp4: 244 CPU float16 faults in the stock build, 0 in the patched build, 16 GPU float32 faults in both."
  let faults ← IO.ofExcept (checkMxfp8 stock patched)
  IO.println "mxfp8: 65536-word fingerprints of the oracle, the stock CPU, the patched CPU and both GPU runs equal the model."
  IO.println s!"mxfp8: the model and the stock build agree on all {faults} CPU float16 faults, 0 in the patched build."
  unless wideningFailures == 0 do throw (IO.userError s!"{wideningFailures} words do not widen exactly")
  IO.println "f16ToF32: 65536/65536 words widen with the same sign and the exact magnitude, NaN to 0x7fc00000."
  if let [tablePath] := rest then
    let header := "path\tscale\tnibble\texact\tfault\treference\tstock\tpatched"
    IO.FS.writeFile tablePath ("\n".intercalate (header :: table.toList) ++ "\n")
    IO.println s!"Wrote {table.size} fault rows to {tablePath}."
