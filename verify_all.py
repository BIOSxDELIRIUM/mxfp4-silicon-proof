#!/usr/bin/env python3
"""End-to-End Deterministic Verifier & Hostile Mutation Auditor for `MXFP4-SILICON-PROOF`.

Executes five independent hardware + formal verification layers with zero mocks:
  1. Source Hygiene, Import Allowlist & Privacy Gate:
     Verifies zero `sorry` / `native_decide` / `axiom` in Lean sources (with balanced nested
     comment stripping), strict Lean import allowlist (`Mxfp4Spec.lean` zero imports;
     `Proofs.lean` only `Lean.Elab.Frontend` + `Std.Tactic.BVDecide`), zero runs of `>= 9`
     consecutive digits (`\\d{9,}`), zero host-user path literals, and zero `__pycache__`.
  2. Lean 4.33.1 Kernel & `#print axioms` Audit (`Mxfp4Spec.lean` + `Proofs.lean`):
     Verifies `lean --version` is `4.33.1`, compiles both files (`< 12s` SLA on `Proofs.lean`),
     parses multiline `#print axioms` blocks across all 14 lemmas & theorems, and pins LRAT
     reflection axioms strictly to the 14 expected `Mxfp4SiliconProofs.*` theorem stems.
  3. Mach-O ARM64 Disassembly Zero-Branch & Zero-LUT Audit:
     Compiles standalone C99 64-bit SWAR `.dylib` via `/usr/bin/clang -O3 -arch arm64 -shared` and
     audits `/usr/bin/otool -tv` disassembly of standalone symbols `_mxfp4_swar_unpack4_u64` &
     `_nvfp4_swar_unpack4_u64` for zero branch instructions and zero memory-load / LUT ops, plus
     batch symbols `_mxfp4_swar_unpack_batch` & `_nvfp4_swar_unpack_batch` for zero `adr`/`tbl`/`tbx`
     table lookups (Metal compute kernels include a grid-bounds guard and device-buffer load/store).
  4. Live Apple M5 Pro Metal GPU + ARM64 `.dylib` Exhaustive Bit-Parity & Throughput Benchmark:
     Sweeps 100% of scalar `(nibble, scale)` states (`4,096` `MXFP4` + `4,096` `NVFP4`) on direct
     standalone C symbols, batch C loops, and live Apple M5 Pro Metal GPU, plus `262,144` packed
     4-lane `uint64_t` blocks (`1,048,576` Binary16 lanes), verifying `0` bit mismatches and
     recording `GWeights/s` & cached/shared-buffer logical `GB/s` (`11 B/block` across repeated
     compute encoders, not cold DRAM bandwidth).
  5. 5/5 Genuine Single-Bit (`Hamming distance == 1`) Hostile SWAR Mutation Rejection Matrix:
     First verifies the unmutated `ProofsMut.lean` (`MXFP4` + `NVFP4` `bv_decide` harness) compiles
     cleanly (`returncode == 0`), then applies five genuine 1-bit SWAR mutations (`MXFP4` `nzMask`,
     `normExp` bias, subnormal RNE tie constant, `qNaN` quiet bit, and `NVFP4` exponent offset) and
     asserts Lean 4 `bv_decide` rejects all `5 / 5` (`returncode != 0`) WITH explicit counterexamples.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mxfp4_swar_metal as silicon_mod  # noqa: E402

ALLOWED_KERNEL_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN_LEAN_TOKENS = (
    "sorry",
    "sorryAx",
    "native_decide",
    "ofReduceBool",
    "trustCompiler",
    "axiom",
    "extern",
    "implemented_by",
)
NINE_DIGITS_RE = re.compile(r"\d{9,}")
HOST_USER_PATH_RE = re.compile("/" + "Users" + "/")

EXPECTED_PROOF_SHORT_NAMES: Tuple[str, ...] = (
    "mxfp4_swar_lane0_eq",
    "mxfp4_swar_lane_homomorphism",
    "mxfp4_swar_unpack4_universal_bit_identity",
    "nvfp4_swar_lane0_eq",
    "nvfp4_swar_lane_homomorphism",
    "nvfp4_swar_unpack4_universal_bit_identity",
    "mxfp4_signed_zero_exact",
    "mxfp4_nan_scale_canonical",
    "nvfp4_nan_and_max_finite_exact",
    "mxfp4_subnormal_rne_ties_exact",
    "mxfp4_swar_zero_cross_lane_interference",
    "bug1_subnormal_e2m1_and_fp16_denormal_clobber",
    "bug2_e8m0_nan_scale_wraps_to_finite",
    "bug3_unmasked_swar_cross_lane_carry_flips_sign",
)

EXPECTED_PROOF_DECLARATIONS: Tuple[str, ...] = tuple(
    f"Mxfp4SiliconProofs.{name}" for name in EXPECTED_PROOF_SHORT_NAMES
)

BV_DECIDE_LRAT_AXIOM_RE = re.compile(
    r"^(?:Mxfp4SiliconProofs\.)?(?:"
    + "|".join(re.escape(name) for name in EXPECTED_PROOF_SHORT_NAMES)
    + r")(?:\._proof_[0-9]+)?\._native\.bv_decide\.ax_[0-9_]+$"
)


def _popcount_u64(val: int) -> int:
    """Python 3.9-compatible popcount (no `int.bit_count()`)."""
    return bin(val).count("1")


def find_lean_toolchain(start: Path = HERE) -> Tuple[Path, Path]:
    """Locate `(elan_home, lean_bin)` walking ancestors from `start` without hardcoded host paths."""
    env_elan = os.environ.get("ELAN_HOME")
    if env_elan:
        eb = Path(env_elan) / "bin" / "lean"
        if eb.is_file():
            return Path(env_elan), eb
    for anc in [start] + list(start.parents):
        cand_home = anc / "toolchains" / "lean"
        cand_bin = cand_home / "bin" / "lean"
        if cand_bin.is_file():
            return cand_home, cand_bin
    raise FileNotFoundError("Could not locate toolchains/lean/bin/lean from workspace ancestors.")


def run_lean_file(lean_path: Path, timeout_sec: float = 60.0) -> Tuple[subprocess.CompletedProcess[str], float]:
    """Execute Lean 4.33.1 on `lean_path` and return `(CompletedProcess, wall_seconds)`."""
    elan_home, lean_bin = find_lean_toolchain(HERE)
    env = dict(os.environ)
    env["ELAN_HOME"] = str(elan_home)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(lean_bin), str(lean_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    return proc, elapsed


def strip_lean_comments(src: str) -> str:
    """Remove `--` line comments and nested `/- ... -/` block comments preserving newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if depth == 0:
            if in_str:
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(nxt)
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
                continue
            if ch == "/" and nxt == "-":
                depth = 1
                out.append(" ")
                i += 2
                continue
            if ch == "-" and nxt == "-":
                while i < n and src[i] != "\n":
                    i += 1
                continue
            out.append(ch)
            i += 1
        else:
            if ch == "/" and nxt == "-":
                depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                out.append(" ")
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
    if depth != 0:
        raise AssertionError("Unclosed `/- ... -/` block comment in Lean source.")
    return "".join(out)


def audit_hygiene_and_privacy() -> Dict[str, Any]:
    """Audit all owned project & test files for forbidden tokens, imports, >=9-digit runs, and paths."""
    owned_files: List[Path] = [
        HERE / "Mxfp4Spec.lean",
        HERE / "Proofs.lean",
        HERE / "mxfp4_swar_metal.py",
        HERE / "verify_all.py",
        HERE / "README.md",
    ]
    test_candidate = HERE.parent.parent / "tests" / "test_mxfp4_silicon_proof.py"
    if test_candidate.is_file():
        owned_files.append(test_candidate)

    lean_imports: Dict[str, List[str]] = {}
    for path in owned_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required project file: {path.name}")
        txt = path.read_text(encoding="utf-8")
        m_digits = NINE_DIGITS_RE.search(txt)
        if m_digits:
            raise AssertionError(
                f"Hygiene violation: >=9 consecutive digits ({m_digits.group(0)!r}) in {path.name}"
            )
        if HOST_USER_PATH_RE.search(txt):
            raise AssertionError(f"Privacy violation: host user path literal found in {path.name}")
        if path.suffix == ".lean":
            code_only = strip_lean_comments(txt)
            for bad in FORBIDDEN_LEAN_TOKENS:
                if re.search(rf"\b{re.escape(bad)}\b", code_only):
                    raise AssertionError(f"Forbidden Lean token {bad!r} found in {path.name}")
            imports = re.findall(r"^\s*import\s+(\S+)", code_only, flags=re.MULTILINE)
            any_import_kw = re.findall(r"\bimport\b", code_only)
            if len(any_import_kw) != len(imports):
                raise AssertionError(f"Non-header `import` token found in {path.name}")
            lean_imports[path.name] = imports
            if path.name == "Mxfp4Spec.lean" and imports != []:
                raise AssertionError(f"Mxfp4Spec.lean must have zero imports, got {imports}")
            if path.name == "Proofs.lean":
                expected_imports = ["Lean.Elab.Frontend", "Std.Tactic.BVDecide"]
                if imports != expected_imports:
                    raise AssertionError(
                        f"Proofs.lean imports {imports} != allowlist {expected_imports}"
                    )
                inc_targets = re.findall(
                    r'^\s*include_sibling\s+"([^"]+)"', code_only, flags=re.MULTILINE
                )
                if inc_targets != ["Mxfp4Spec.lean"]:
                    raise AssertionError(
                        f"Unexpected include_sibling targets in Proofs.lean: {inc_targets}"
                    )

    pycache_dirs = [p.name for p in HERE.rglob("__pycache__")]
    if pycache_dirs:
        raise AssertionError(f"Unexpected __pycache__ inside project dir: {pycache_dirs}")

    return {
        "files_audited": [p.name for p in owned_files],
        "lean_imports": lean_imports,
        "zero_9digit_runs": True,
        "zero_host_path_literals": True,
        "zero_pycache": True,
    }


def parse_lean_axioms_output(text: str) -> Dict[str, List[str]]:
    """Parse both single-line and multiline `#print axioms` declarations from Lean stdout/stderr."""
    parsed: Dict[str, List[str]] = {}
    for m in re.finditer(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", text, flags=re.DOTALL):
        decl = m.group(1).strip()
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        parsed[decl] = axs
    for m in re.finditer(r"'([^']+)' does not depend on any axioms", text):
        parsed[m.group(1).strip()] = []
    return parsed


def audit_lean_kernel_and_axioms(max_compile_sec: float = 12.0) -> Dict[str, Any]:
    """Verify Lean 4.33.1 version, compile `Mxfp4Spec.lean` & `Proofs.lean`, and audit all 14 `#print axioms`."""
    elan_home, lean_bin = find_lean_toolchain(HERE)
    env = dict(os.environ)
    env["ELAN_HOME"] = str(elan_home)
    proc_ver = subprocess.run(
        [str(lean_bin), "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    ver_out = ((proc_ver.stdout or "") + (proc_ver.stderr or "")).strip()
    if proc_ver.returncode != 0 or "4.33.1" not in ver_out:
        raise AssertionError(f"Expected Lean 4.33.1 toolchain, got rc={proc_ver.returncode}: {ver_out!r}")

    spec_path = HERE / "Mxfp4Spec.lean"
    proofs_path = HERE / "Proofs.lean"

    proc_spec, spec_sec = run_lean_file(spec_path, timeout_sec=30.0)
    if proc_spec.returncode != 0:
        raise AssertionError(
            f"Lean failed on Mxfp4Spec.lean:\n{proc_spec.stdout}\n{proc_spec.stderr}"
        )

    proc_proofs, proofs_sec = run_lean_file(proofs_path, timeout_sec=60.0)
    if proc_proofs.returncode != 0:
        raise AssertionError(
            f"Lean failed on Proofs.lean:\n{proc_proofs.stdout}\n{proc_proofs.stderr}"
        )
    if proofs_sec > max_compile_sec:
        raise AssertionError(
            f"Proofs.lean compile time {proofs_sec:.3f}s exceeded SLA {max_compile_sec:.1f}s."
        )

    combined = (proc_proofs.stdout or "") + "\n" + (proc_proofs.stderr or "")
    axioms_map = parse_lean_axioms_output(combined)

    for decl in EXPECTED_PROOF_DECLARATIONS:
        if decl not in axioms_map:
            raise AssertionError(f"Missing `#print axioms` output for {decl}")
        for ax in axioms_map[decl]:
            if ax in ALLOWED_KERNEL_AXIOMS:
                continue
            if BV_DECIDE_LRAT_AXIOM_RE.match(ax):
                continue
            raise AssertionError(f"Forbidden or unpinned axiom {ax!r} in declaration {decl}")

    return {
        "lean_version": ver_out.splitlines()[0] if ver_out else "4.33.1",
        "spec_compile_sec": round(spec_sec, 3),
        "proofs_compile_sec": round(proofs_sec, 3),
        "verified_theorems": len(EXPECTED_PROOF_DECLARATIONS),
        "axioms_by_theorem": axioms_map,
        "all_axioms_clean": True,
    }


def audit_lean_hostile_mutations() -> Dict[str, Any]:
    """Verify unmutated baseline passes (`rc == 0`) and Lean `bv_decide` rejects 5/5 1-bit SWAR mutations
    (`MXFP4` + `NVFP4`, `Hamming distance == 1`) with concrete counterexamples."""
    orig_spec = (HERE / "Mxfp4Spec.lean").read_text(encoding="utf-8")
    proofs_lines = (HERE / "Proofs.lean").read_text(encoding="utf-8").splitlines()
    header_idx = 0
    for i, ln in enumerate(proofs_lines):
        if ln.strip().startswith("namespace Mxfp4SiliconProofs"):
            header_idx = i
            break
    minimal_proof_harness = "\n".join(proofs_lines[:header_idx]) + (
        "\nnamespace Mxfp4MutHarness\nopen Mxfp4SiliconProof\n"
        "theorem mut_check_mxfp4 (nibble : BitVec 4) (scale : BitVec 8) :\n"
        "    (mxfp4SwarUnpack4 (nibble.zeroExtend 16) scale).truncate 16 = mxfp4ToFp16 nibble scale := by\n"
        "  bv_decide\n"
        "theorem mut_check_nvfp4 (nibble : BitVec 4) (scale : BitVec 8) :\n"
        "    (nvfp4SwarUnpack4 (nibble.zeroExtend 16) scale).truncate 16 = nvfp4ToFp16 nibble scale := by\n"
        "  bv_decide\n"
        "end Mxfp4MutHarness\n"
    )

    # Each tuple: (name, target_snippet, replacement_snippet, orig_u64_const, mut_u64_const)
    mutations: Tuple[Tuple[str, str, str, int, int], ...] = (
        (
            "mut1_mxfp4_nz_mask_1bit",
            "let nzMask : BitVec 64 := swarMask16 nzBit",
            "let nzMask : BitVec 64 := (swarMask16 nzBit) ^^^ 1#64",
            0,
            1,
        ),
        (
            "mut2_mxfp4_norm_exp_bias_1bit",
            "0x018F_018F_018F_018F#64",
            "0x018F_018F_018F_018E#64",
            0x018F_018F_018F_018F,
            0x018F_018F_018F_018E,
        ),
        (
            "mut3_mxfp4_subnormal_rne_tie_1bit",
            "15#64 - halfVal",
            "14#64 - halfVal",
            15,
            14,
        ),
        (
            "mut4_mxfp4_nan_quiet_bit_1bit",
            "(finiteOrInf &&& (~~~nanMask)) ||| (0x7E00_7E00_7E00_7E00#64 &&& nanMask)",
            "(finiteOrInf &&& (~~~nanMask)) ||| (0x7E00_7E00_7E00_7C00#64 &&& nanMask)",
            0x7E00_7E00_7E00_7E00,
            0x7E00_7E00_7E00_7C00,
        ),
        (
            "mut5_nvfp4_exp_offset_1bit",
            "eScEff + 4#64",
            "eScEff + 5#64",
            4,
            5,
        ),
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="mxfp4_lean_mut_"))
    results: List[Dict[str, Any]] = []
    baseline_sec = 0.0
    try:
        mut_proof_path = tmp_dir / "ProofsMut.lean"
        mut_spec_path = tmp_dir / "Mxfp4Spec.lean"
        mut_proof_path.write_text(minimal_proof_harness, encoding="utf-8")

        # Baseline control: unmutated Mxfp4Spec.lean + ProofsMut.lean MUST pass with returncode == 0
        mut_spec_path.write_text(orig_spec, encoding="utf-8")
        base_proc, baseline_sec = run_lean_file(mut_proof_path, timeout_sec=45.0)
        if base_proc.returncode != 0:
            raise AssertionError(
                f"Unmutated ProofsMut.lean baseline failed (rc={base_proc.returncode}):\n"
                f"{base_proc.stdout}\n{base_proc.stderr}"
            )

        for name, target, replacement, c_orig, c_mut in mutations:
            hamming = _popcount_u64(c_orig ^ c_mut)
            if hamming != 1:
                raise AssertionError(
                    f"Mutation {name} must have Hamming distance 1, got {hamming}"
                )
            if orig_spec.count(target) != 1:
                raise AssertionError(
                    f"Mutation target must appear uniquely in Mxfp4Spec.lean ({orig_spec.count(target)}): {target!r}"
                )
            mutated_spec = orig_spec.replace(target, replacement, 1)
            if mutated_spec == orig_spec:
                raise AssertionError(f"Mutation {name} produced identical source.")
            mut_spec_path.write_text(mutated_spec, encoding="utf-8")
            proc, sec = run_lean_file(mut_proof_path, timeout_sec=45.0)
            if proc.returncode == 0:
                raise AssertionError(f"SOUNDNESS FAILURE: Lean accepted mutated SWAR circuit {name}!")
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            found_cex = "counterexample" in combined.lower()
            if not found_cex:
                raise AssertionError(
                    f"Mutation {name} failed without a bv_decide counterexample (possible syntax/elab error):\n"
                    f"{combined}"
                )
            results.append(
                {
                    "mutation": name,
                    "hamming_distance_bits": hamming,
                    "rejected": True,
                    "returncode": proc.returncode,
                    "counterexample_emitted": found_cex,
                    "elapsed_sec": round(sec, 3),
                }
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "baseline_unmutated_ok": True,
        "baseline_elapsed_sec": round(baseline_sec, 3),
        "mutations_tested": len(results),
        "mutations_rejected": len(results),
        "details": results,
    }


def run_all_verifications() -> Dict[str, Any]:
    """Run all five deterministic verification layers and return structured JSON summary."""
    t_start = time.perf_counter()
    hygiene = audit_hygiene_and_privacy()
    lean_audit = audit_lean_kernel_and_axioms(max_compile_sec=12.0)
    silicon_audit = silicon_mod.verify_silicon_parity_and_benchmarks()
    mutation_audit = audit_lean_hostile_mutations()
    total_sec = time.perf_counter() - t_start

    return {
        "project": "mxfp4_silicon_proof",
        "status": "PASS",
        "total_elapsed_sec": round(total_sec, 3),
        "hygiene_and_privacy": hygiene,
        "lean_kernel_proof_audit": {
            "lean_version": lean_audit["lean_version"],
            "spec_compile_sec": lean_audit["spec_compile_sec"],
            "proofs_compile_sec": lean_audit["proofs_compile_sec"],
            "verified_theorems": lean_audit["verified_theorems"],
            "all_axioms_clean": lean_audit["all_axioms_clean"],
        },
        "silicon_execution_audit": silicon_audit,
        "lean_hostile_mutation_audit": mutation_audit,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ = argv
    summary = run_all_verifications()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
