import Lean.Data.Json
import Mlx0325CpuF16BugProof

/-! Executable bridge between the proved functions and the raw M5 measurement. -/
open Lean Mlx0325 Mxfp4SiliconProof

private def checkMatrix (matrix : Json) : Except String Unit := do
  let columns ← matrix.getObjValAs? (Array String) "columns"
  unless columns == #["scale", "nibble", "exact", "ref16", "cpu16", "ref32", "gpu32", "fix16"] do
    throw "unexpected matrix columns"
  let rows ← (← matrix.getObjVal? "rows").getArr?
  unless rows.size == 4096 do throw s!"expected 4096 rows, got {rows.size}"
  for i in [:rows.size] do
    let row ← rows[i]!.getArr?
    unless row.size == columns.size do throw s!"wrong row length at {i}"
    let n := BitVec.ofNat 4 (i % 16)
    let s := BitVec.ofNat 8 (i / 16)
    let scale := e8m0ToF32 s
    let ref32 := f32Mul (e2m1ToF32 n) scale
    -- The GPU trace flushes both subnormal scale inputs and subnormal results.
    let mag := ref32 &&& 0x7fffffff
    let gpu := if scale.toNat < 0x00800000 || mag.toNat < 0x00800000 then ref32 - mag else ref32
    let words := #[(0, s.toNat), (1, n.toNat), (3, (mxfp4ToFp16 n s).toNat),
      (4, (cpuF16 n s).toNat), (5, ref32.toNat), (6, gpu.toNat), (7, (promotedF16 n s).toNat)]
    for (column, model) in words do
      let actual ← row[column]!.getNat?
      unless actual == model do
        throw s!"scale {s.toNat}, nibble {n.toNat}, {columns[column]!}: matrix {actual}, model {model}"

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected a measurement JSON path")
  let matrix ← IO.ofExcept <| Json.parse (← IO.FS.readFile path)
  IO.ofExcept (checkMatrix matrix)
  IO.println "4096/4096 coordinate pairs and all five raw-word columns agree."
