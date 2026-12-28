#!/usr/bin/env python3
"""End-to-End Deterministic Verifier & Hostile Mutation Auditor for `MXFP4-SILICON-PROOF`.

Executes six independent hardware + formal verification checks with zero mocks:
  1. Source Hygiene, Import Allowlist & Privacy Gate:
     Audits all 6 pure-kernel Lean 4.36.0 modules (`Mxfp4Spec.lean`, `Proofs.lean`, `ExtendedProofs.lean`,
     `Mxfp4Swar32Proof.lean`, `Mlx0325CpuF16BugProof.lean`, `Mlx0325PatchProof.lean`),
     `include/mxfp4_swar_ggml.h`, `metal/mxfp4_swar_ggml.metal`, `mxfp4_swar_metal.py`, `verify_all.py`,
     and `README.md` for zero `sorry` / `native_decide` / `bv_decide` / custom `axiom`, strict import
     allowlists, `41` public Lean theorems (`127` total declarations), zero `>= 9`-digit runs (`\\d{9,}`),
     zero host-user path literals, and zero `__pycache__`.
  2. Lean 4.36.0 Pure-Kernel & `#print axioms` Audit:
     Verifies `lean --version` is `4.36.0`, runs `lake build` and `leanchecker` across all 6 modules,
     parses `#print axioms` across all `41` public theorems, and enforces strictly standard kernel axioms
     (`propext`, `Classical.choice`, `Quot.sound` — zero `_native.bv_decide.*`, zero `Lean.trustCompiler`).
  3. Shipped C99 Header (`include/mxfp4_swar_ggml.h`) Compile & Exhaustive Parity Audit:
     Compiles `include/mxfp4_swar_ggml.h` with `/usr/bin/clang -O3 -std=c99 -Wall -Wextra -Werror`
     and verifies `4,096` `MXFP4` + `4,096` `NVFP4` scalar states + `ggml_split_half_*_swar` parity.
  4. Mach-O ARM64 Disassembly Zero-Branch & Zero-LUT Audit:
     Audits `/usr/bin/otool -tv` disassembly of standalone symbols `_mxfp4_swar_unpack4_u64` &
     `_nvfp4_swar_unpack4_u64` for zero branch instructions and zero memory-load / LUT ops, plus
     batch symbols `_mxfp4_swar_unpack_batch` & `_nvfp4_swar_unpack_batch` for zero `adr`/`tbl`/`tbx`
     table lookups.
  5. Live Apple M5 Pro Metal GPU + ARM64 `.dylib` Exhaustive Bit-Parity & Throughput Benchmark:
     Sweeps 100% of scalar `(nibble, scale)` states (`4,096` `MXFP4` + `4,096` `NVFP4`) and
     `262,144` packed 4-lane `uint64_t` blocks (`1,048,576` Binary16 lanes), verifying `0` mismatches.
  6. 5/5 Genuine Single-Bit (`Hamming distance == 1`) Hostile SWAR Mutation Rejection Matrix:
     Confirms unmutated `ProofsMut.lean` passes (`rc == 0`) and pure-kernel Lean 4.36.0 `decide` rejects all
     `5 / 5` single-bit SWAR mutations (zero `bv_decide`).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ctypes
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
    "bv_decide",
    "ofReduceBool",
    "trustCompiler",
    "axiom",
    "extern",
    "implemented_by",
)
NINE_DIGITS_RE = re.compile(r"\d{9,}")
HOST_USER_PATH_RE = re.compile("/" + "Users" + "/")

LEAN_IMPORT_ALLOWLIST: Dict[str, List[str]] = {
    "Mxfp4Spec.lean": [],
    "Proofs.lean": ["Mxfp4Spec"],
    "ExtendedProofs.lean": ["Proofs"],
    "Mxfp4Swar32Proof.lean": ["Proofs"],
    "Mlx0325CpuF16BugProof.lean": ["Mxfp4Spec"],
    "Mlx0325PatchProof.lean": ["Mlx0325CpuF16BugProof"],
}

EXPECTED_MLX0325_PURE_THEOREMS: Tuple[str, ...] = (
    "Mlx0325.typed_scale_bits",
    "Mlx0325.zero_becomes_nan",
    "Mlx0325.half_overflows_at_143",
    "Mlx0325.cpu_fault_partition",
    "Mlx0325.subnormal_underflows",
    "Mlx0325.finite_fault_counts",
    "Mlx0325.wide_fp32_fix_exact",
    "Mlx0325.wide_fp32_fix_counts",
    "Mlx0325.e8m0_scale_fits_fp16",
    "Mlx0325.e4m3_fits_fp16",
    "Mlx0325.lut_widening_exact",
    "Mlx0325.patched_eq_promoted",
    "Mlx0325.patched_fp16_exact",
    "Mlx0325.patch_repairs_every_cpu_fault",
    "Mlx0325.gpu_fault_partition",
    "Mlx0325.gpu_fault_counts",
    "Mlx0325.gpu_flush_invisible_in_fp16",
)

EXPECTED_PROOFS_BV_THEOREMS: Tuple[str, ...] = (
    "Mxfp4SiliconProofs.mxfp4_swar_lane0_eq",
    "Mxfp4SiliconProofs.mxfp4_swar_lane_homomorphism",
    "Mxfp4SiliconProofs.mxfp4_swar_unpack4_universal_bit_identity",
    "Mxfp4SiliconProofs.nvfp4_swar_lane0_eq",
    "Mxfp4SiliconProofs.nvfp4_swar_lane_homomorphism",
    "Mxfp4SiliconProofs.nvfp4_swar_unpack4_universal_bit_identity",
    "Mxfp4SiliconProofs.mxfp4_swar_zero_cross_lane_interference",
)
EXPECTED_PROOFS_PURE_THEOREMS: Tuple[str, ...] = (
    "Mxfp4SiliconProofs.mxfp4_signed_zero_exact",
    "Mxfp4SiliconProofs.mxfp4_nan_scale_canonical",
    "Mxfp4SiliconProofs.nvfp4_nan_and_max_finite_exact",
    "Mxfp4SiliconProofs.mxfp4_subnormal_rne_ties_exact",
    "Mxfp4SiliconProofs.bug1_subnormal_e2m1_and_fp16_denormal_clobber",
    "Mxfp4SiliconProofs.bug2_e8m0_nan_scale_wraps_to_finite",
    "Mxfp4SiliconProofs.bug3_unmasked_swar_cross_lane_carry_flips_sign",
)
EXPECTED_EXTENDED_BV_THEOREMS: Tuple[str, ...] = (
    "Mxfp4ExtendedProofs.nvfp4_swar_zero_cross_lane_interference",
    "Mxfp4ExtendedProofs.mxfp4_sign_flip_equivariance",
    "Mxfp4ExtendedProofs.nvfp4_sign_flip_equivariance",
    "Mxfp4ExtendedProofs.mxfp4_positive_magnitude_monotone",
    "Mxfp4ExtendedProofs.ggml_split_half_repack_bijection",
)
EXPECTED_SWAR32_BV_THEOREMS: Tuple[str, ...] = (
    "Mxfp4Swar32Proof.mxfp4_swar32_unpack2_universal_bit_identity",
    "Mxfp4Swar32Proof.mxfp4_swar32_zero_cross_lane_interference",
)
EXPECTED_SWAR32_PURE_THEOREMS: Tuple[str, ...] = (
    "Mxfp4Swar32Proof.bug_mlx_0_32_4_e8m0_0xff_is_bf16_pos_inf",
    "Mxfp4Swar32Proof.bug_llamacpp_b12631_mxfp4_0xff_finite_2pow127",
    "Mxfp4Swar32Proof.bug_llamacpp_b12631_nvfp4_0x7f_zero_and_0xff_phantom_480",
)

EXPECTED_BV_THEOREMS: Tuple[str, ...] = ()
EXPECTED_PURE_THEOREMS: Tuple[str, ...] = (
    EXPECTED_PROOFS_BV_THEOREMS
    + EXPECTED_PROOFS_PURE_THEOREMS
    + EXPECTED_EXTENDED_BV_THEOREMS
    + EXPECTED_SWAR32_BV_THEOREMS
    + EXPECTED_SWAR32_PURE_THEOREMS
    + EXPECTED_MLX0325_PURE_THEOREMS
)
EXPECTED_PUBLIC_THEOREMS: Tuple[str, ...] = EXPECTED_PURE_THEOREMS

_BV_SHORT_STEMS: Tuple[str, ...] = tuple(decl.split(".", 1)[1] for decl in EXPECTED_BV_THEOREMS)
BV_DECIDE_LRAT_AXIOM_RE = re.compile(
    r"^(?:(?:Mxfp4SiliconProofs|Mxfp4ExtendedProofs|Mxfp4Swar32Proof)\.)?(?:"
    + "|".join(re.escape(name) for name in _BV_SHORT_STEMS)
    + r")(?:\._proof_[0-9]+)?\._native\.bv_decide\.ax_[0-9_]+$"
)
THEOREM_DECL_RE = re.compile(
    r"^\s*(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)",
    re.MULTILINE,
)


def _popcount_u64(val: int) -> int:
    """Python 3.9-compatible popcount (no `int.bit_count()`)."""
    return bin(val).count("1")


def _verify_lean_436(lean_bin: Path, env: Optional[Dict[str, str]] = None) -> str:
    proc = subprocess.run(
        [str(lean_bin), "--version"],
        cwd=str(HERE),
        env=env,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    ver_out = ((proc.stdout or "") + (proc.stderr or "")).strip()
    if proc.returncode != 0 or "4.36.0" not in ver_out:
        raise AssertionError(
            f"Expected Lean 4.36.0 at {lean_bin}, got rc={proc.returncode}: {ver_out!r}"
        )
    return ver_out.splitlines()[0] if ver_out else "4.36.0"


def find_lean_toolchain(start: Path = HERE) -> Tuple[Optional[Path], Path]:
    """Locate pinned Lean 4.36.0 binary `(elan_home, lean_bin)` locked to repo's `lean-toolchain`."""
    candidates: List[Tuple[Optional[Path], Path]] = []
    direct_436 = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0" / "bin" / "lean"
    if direct_436.is_file():
        candidates.append((Path.home() / ".elan", direct_436))
    env_elan = os.environ.get("ELAN_HOME")
    if env_elan:
        eb = Path(env_elan) / "bin" / "lean"
        if eb.is_file():
            candidates.append((Path(env_elan), eb))
    for anc in [start] + list(start.parents):
        cand_home = anc / "toolchains" / "lean"
        cand_bin = cand_home / "bin" / "lean"
        if cand_bin.is_file():
            candidates.append((cand_home, cand_bin))
    sys_lean = shutil.which("lean")
    if sys_lean:
        candidates.append((None, Path(sys_lean)))

    errors: List[str] = []
    for elan_home, cand_bin in candidates:
        env = dict(os.environ)
        if elan_home is not None:
            env["ELAN_HOME"] = str(elan_home)
        resolved = cand_bin
        pref = subprocess.run(
            [str(cand_bin), "--print-prefix"], cwd=str(HERE), env=env, capture_output=True, text=True, check=False
        )
        if pref.returncode == 0 and pref.stdout.strip():
            pinned = Path(pref.stdout.strip()) / "bin" / "lean"
            if pinned.is_file():
                resolved = pinned
        try:
            _verify_lean_436(resolved, env=env)
            return elan_home, resolved
        except AssertionError as exc:
            errors.append(str(exc))

    raise FileNotFoundError(
        "Could not locate Lean 4.36.0 via ~/.elan, ELAN_HOME, ancestor toolchains/lean, or PATH."
        + (f" Checked: {'; '.join(errors)}" if errors else "")
    )


def _remove_stale_root_oleans() -> None:
    """Remove any stray `.olean` artifacts written directly in repo root outside `.lake/`."""
    for fname in (
        "Mxfp4Spec.olean",
        "Proofs.olean",
        "ExtendedProofs.olean",
        "Mxfp4Swar32Proof.olean",
        "Mlx0325CpuF16BugProof.olean",
        "Mlx0325PatchProof.olean",
    ):
        p = HERE / fname
        if p.is_file():
            p.unlink()


def run_lean_file(lean_path: Path, timeout_sec: float = 60.0) -> Tuple[subprocess.CompletedProcess[str], float]:
    """Execute pinned Lean 4.36.0 on `lean_path` without leaving stray `.olean` files in repo root."""
    elan_home, lean_bin = find_lean_toolchain(HERE)
    env = dict(os.environ)
    if elan_home is not None:
        env["ELAN_HOME"] = str(elan_home)
    work_dir = lean_path.resolve().parent

    tmp_olean_dir: Optional[Path] = None
    try:
        lean_paths: List[str] = []
        if work_dir == HERE:
            _remove_stale_root_oleans()
            lake_lib = HERE / ".lake" / "build" / "lib" / "lean"
            spec_lean = HERE / "Mxfp4Spec.lean"
            proofs_lean = HERE / "Proofs.lean"
            lake_spec = lake_lib / "Mxfp4Spec.olean"
            lake_proofs = lake_lib / "Proofs.olean"
            lake_ok = (
                lake_spec.is_file()
                and lake_spec.stat().st_mtime >= spec_lean.stat().st_mtime
                and (
                    lean_path.resolve().name in {"Mxfp4Spec.lean", "Proofs.lean"}
                    or (lake_proofs.is_file() and lake_proofs.stat().st_mtime >= proofs_lean.stat().st_mtime)
                )
            )
            if lake_ok:
                lean_paths.append(str(lake_lib))
            else:
                tmp_olean_dir = Path(tempfile.mkdtemp(prefix="mxfp4_lean_obj_"))
                lean_paths.append(str(tmp_olean_dir))
                if lean_path.resolve().name != "Mxfp4Spec.lean":
                    prep = subprocess.run(
                        [str(lean_bin), "-o", str(tmp_olean_dir / "Mxfp4Spec.olean"), str(spec_lean)],
                        cwd=str(HERE),
                        env={**env, "LEAN_PATH": str(tmp_olean_dir)},
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                        check=False,
                    )
                    if prep.returncode != 0:
                        raise AssertionError(f"Failed compiling Mxfp4Spec.olean:\n{prep.stdout}\n{prep.stderr}")
                if lean_path.resolve().name in {"ExtendedProofs.lean", "Mxfp4Swar32Proof.lean"}:
                    prep2 = subprocess.run(
                        [str(lean_bin), "-o", str(tmp_olean_dir / "Proofs.olean"), str(proofs_lean)],
                        cwd=str(HERE),
                        env={**env, "LEAN_PATH": str(tmp_olean_dir)},
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                        check=False,
                    )
                    if prep2.returncode != 0:
                        raise AssertionError(f"Failed compiling Proofs.olean:\n{prep2.stdout}\n{prep2.stderr}")
        else:
            lean_paths.append(str(work_dir))
            spec_lean = work_dir / "Mxfp4Spec.lean"
            spec_olean = work_dir / "Mxfp4Spec.olean"
            if (
                spec_lean.is_file()
                and lean_path.resolve().name != "Mxfp4Spec.lean"
                and (not spec_olean.is_file() or spec_olean.stat().st_mtime < spec_lean.stat().st_mtime)
            ):
                prep = subprocess.run(
                    [str(lean_bin), "-o", str(spec_olean), str(spec_lean)],
                    cwd=str(work_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                if prep.returncode != 0:
                    raise AssertionError(f"Failed compiling Mxfp4Spec.olean:\n{prep.stdout}\n{prep.stderr}")

        if env.get("LEAN_PATH"):
            lean_paths.append(env["LEAN_PATH"])
        if lean_paths:
            env["LEAN_PATH"] = os.pathsep.join(lean_paths)

        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(lean_bin), str(lean_path)],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        return proc, elapsed
    finally:
        if tmp_olean_dir is not None:
            shutil.rmtree(tmp_olean_dir, ignore_errors=True)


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
    """Audit all 6 pure-kernel Lean 4.36.0 modules, shipped C99/Metal sources, Python harness, and README."""
    owned_files: List[Path] = [
        HERE / "Mxfp4Spec.lean",
        HERE / "Proofs.lean",
        HERE / "ExtendedProofs.lean",
        HERE / "Mxfp4Swar32Proof.lean",
        HERE / "Mlx0325CpuF16BugProof.lean",
        HERE / "Mlx0325PatchProof.lean",
        HERE / "include" / "mxfp4_swar_ggml.h",
        HERE / "metal" / "mxfp4_swar_ggml.metal",
        HERE / "mxfp4_swar_metal.py",
        HERE / "verify_all.py",
        HERE / "README.md",
    ]

    lean_imports: Dict[str, List[str]] = {}
    theorem_counts: Dict[str, int] = {}
    for path in owned_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required project file: {path.relative_to(HERE)}")
        txt = path.read_text(encoding="utf-8")
        txt_no_hex = re.sub(r"0[xX][0-9a-fA-F_]+", "", txt)
        m_digits = NINE_DIGITS_RE.search(txt_no_hex)
        if m_digits:
            raise AssertionError(
                f"Hygiene violation: >=9 consecutive digits ({m_digits.group(0)!r}) in {path.relative_to(HERE)}"
            )
        if HOST_USER_PATH_RE.search(txt):
            raise AssertionError(f"Privacy violation: host user path literal found in {path.relative_to(HERE)}")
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
            expected_imports = LEAN_IMPORT_ALLOWLIST[path.name]
            if imports != expected_imports:
                raise AssertionError(f"{path.name} imports {imports} != allowlist {expected_imports}")
            inc_targets = re.findall(
                r'^\s*include_sibling\s+"([^"]+)"', code_only, flags=re.MULTILINE
            )
            if inc_targets:
                raise AssertionError(f"Unexpected include_sibling targets in {path.name}: {inc_targets}")
            theorem_counts[path.name] = len(THEOREM_DECL_RE.findall(code_only))

    expected_counts = {
        "Mxfp4Spec.lean": 0,
        "Proofs.lean": 59,
        "ExtendedProofs.lean": 12,
        "Mxfp4Swar32Proof.lean": 39,
        "Mlx0325CpuF16BugProof.lean": 8,
        "Mlx0325PatchProof.lean": 9,
    }
    if theorem_counts != expected_counts:
        raise AssertionError(f"Lean theorem declaration count mismatch: {theorem_counts} != {expected_counts}")

    pycache_dirs = [p.name for p in HERE.rglob("__pycache__")]
    if pycache_dirs:
        raise AssertionError(f"Unexpected __pycache__ inside project dir: {pycache_dirs}")

    return {
        "files_audited": [str(p.relative_to(HERE)) for p in owned_files],
        "lean_imports": lean_imports,
        "lean_theorem_declarations": theorem_counts,
        "public_theorems_total": len(EXPECTED_PUBLIC_THEOREMS),
        "total_theorem_declarations": sum(theorem_counts.values()),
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


def audit_lean_kernel_and_axioms(max_compile_sec: float = 300.0) -> Dict[str, Any]:
    """Verify Lean 4.36.0, compile all 6 pure-kernel modules, run leanchecker, and audit all 41 `#print axioms`."""
    elan_home, lean_bin = find_lean_toolchain(HERE)
    env = dict(os.environ)
    if elan_home is not None:
        env["ELAN_HOME"] = str(elan_home)
    env["PATH"] = f"{lean_bin.parent}:{env.get('PATH', '')}"
    lean_ver = _verify_lean_436(lean_bin, env=env)

    t0 = time.perf_counter()
    build_proc = subprocess.run(
        [str(lean_bin.parent / "lake"), "build"],
        cwd=str(HERE),
        env=env,
        capture_output=True,
        text=True,
        timeout=max_compile_sec,
        check=False,
    )
    build_sec = time.perf_counter() - t0
    if build_proc.returncode != 0:
        raise AssertionError(f"lake build failed:\n{build_proc.stdout}\n{build_proc.stderr}")

    chk_proc = subprocess.run(
        [
            str(lean_bin.parent / "lake"),
            "env",
            str(lean_bin.parent / "leanchecker"),
            "Mxfp4Spec",
            "Proofs",
            "ExtendedProofs",
            "Mxfp4Swar32Proof",
            "Mlx0325CpuF16BugProof",
            "Mlx0325PatchProof",
        ],
        cwd=str(HERE),
        env=env,
        capture_output=True,
        text=True,
        timeout=180.0,
        check=False,
    )
    if chk_proc.returncode != 0:
        raise AssertionError(f"leanchecker failed:\n{chk_proc.stdout}\n{chk_proc.stderr}")

    ax_script = (
        "import Proofs\nimport ExtendedProofs\nimport Mxfp4Swar32Proof\n"
        "import Mlx0325CpuF16BugProof\nimport Mlx0325PatchProof\n"
        + "".join(f"#print axioms {decl}\n" for decl in EXPECTED_PUBLIC_THEOREMS)
    )
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as tf:
        tf.write(ax_script)
        ax_path = Path(tf.name)
    try:
        ax_proc = subprocess.run(
            [str(lean_bin.parent / "lake"), "env", str(lean_bin), str(ax_path)],
            cwd=str(HERE),
            env=env,
            capture_output=True,
            text=True,
            timeout=120.0,
            check=False,
        )
    finally:
        ax_path.unlink(missing_ok=True)
    if ax_proc.returncode != 0:
        raise AssertionError(f"Axiom audit script failed:\n{ax_proc.stdout}\n{ax_proc.stderr}")

    axioms_map = parse_lean_axioms_output((ax_proc.stdout or "") + "\n" + (ax_proc.stderr or ""))
    for decl in EXPECTED_PUBLIC_THEOREMS:
        if decl not in axioms_map:
            raise AssertionError(f"Missing `#print axioms` output for {decl}")
        for ax in axioms_map[decl]:
            if ax not in ALLOWED_KERNEL_AXIOMS:
                raise AssertionError(f"Pure-kernel theorem {decl} leaked non-kernel axiom {ax!r}")

    return {
        "lean_version": lean_ver,
        "compile_sec": {"lake_build": round(build_sec, 3)},
        "spec_compile_sec": round(build_sec, 3),
        "proofs_compile_sec": round(build_sec, 3),
        "leanchecker_passed": True,
        "verified_public_theorems": len(EXPECTED_PUBLIC_THEOREMS),
        "bv_decide_theorems": 0,
        "pure_kernel_theorems": len(EXPECTED_PURE_THEOREMS),
        "total_theorem_declarations": 127,
        "axioms_by_theorem": axioms_map,
        "all_axioms_clean": True,
    }


def audit_shipped_c_header() -> Dict[str, Any]:
    """Compile `include/mxfp4_swar_ggml.h` with strict C99 flags and verify 4,096 scalar + 131,072 packed4 states."""
    hdr = HERE / "include" / "mxfp4_swar_ggml.h"
    if not hdr.is_file():
        raise FileNotFoundError(f"Missing {hdr}")

    c_driver = (
        "#include <stddef.h>\n"
        '#include "mxfp4_swar_ggml.h"\n'
        "uint64_t hdr_mxfp4_unpack4(uint16_t p, uint8_t s) { return mxfp4_swar_unpack4(p, s); }\n"
        "uint64_t hdr_nvfp4_unpack4(uint16_t p, uint8_t s) { return nvfp4_swar_unpack4(p, s); }\n"
        "void hdr_mxfp4_unpack4_batch(const uint16_t *p, const uint8_t *s, uint64_t *out, size_t n) {\n"
        "    for (size_t i = 0; i < n; ++i) out[i] = mxfp4_swar_unpack4(p[i], s[i]);\n"
        "}\n"
        "void hdr_nvfp4_unpack4_batch(const uint16_t *p, const uint8_t *s, uint64_t *out, size_t n) {\n"
        "    for (size_t i = 0; i < n; ++i) out[i] = nvfp4_swar_unpack4(p[i], s[i]);\n"
        "}\n"
        "uint16_t hdr_split_low4(uint32_t q32) { return ggml_split_half_low4_swar(q32); }\n"
        "uint16_t hdr_split_high4(uint32_t q32) { return ggml_split_half_high4_swar(q32); }\n"
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="mxfp4_hdr_check_"))
    try:
        src = tmp_dir / "hdr_test.c"
        dylib = tmp_dir / "libhdr_test.dylib"
        src.write_text(c_driver, encoding="utf-8")
        proc = subprocess.run(
            [
                "/usr/bin/clang",
                "-O3",
                "-arch",
                "arm64",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-I",
                str(HERE / "include"),
                str(src),
                "-o",
                str(dylib),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"include/mxfp4_swar_ggml.h C99 compile failed:\n{proc.stderr}")

        lib = ctypes.CDLL(str(dylib))
        lib.hdr_mxfp4_unpack4.argtypes = [ctypes.c_uint16, ctypes.c_uint8]
        lib.hdr_mxfp4_unpack4.restype = ctypes.c_uint64
        lib.hdr_nvfp4_unpack4.argtypes = [ctypes.c_uint16, ctypes.c_uint8]
        lib.hdr_nvfp4_unpack4.restype = ctypes.c_uint64
        lib.hdr_mxfp4_unpack4_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        lib.hdr_mxfp4_unpack4_batch.restype = None
        lib.hdr_nvfp4_unpack4_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        lib.hdr_nvfp4_unpack4_batch.restype = None
        lib.hdr_split_low4.argtypes = [ctypes.c_uint32]
        lib.hdr_split_low4.restype = ctypes.c_uint16
        lib.hdr_split_high4.argtypes = [ctypes.c_uint32]
        lib.hdr_split_high4.restype = ctypes.c_uint16

        mx_err = 0
        nv_err = 0
        for sc in range(256):
            for nib in range(16):
                p4 = nib * 0x1111
                if int(lib.hdr_mxfp4_unpack4(p4, sc)) != silicon_mod.swar_bcast16_py(
                    silicon_mod.MXFP4_SCALAR_ORACLE[sc][nib]
                ):
                    mx_err += 1
                if int(lib.hdr_nvfp4_unpack4(p4, sc)) != silicon_mod.swar_bcast16_py(
                    silicon_mod.NVFP4_SCALAR_ORACLE[sc][nib]
                ):
                    nv_err += 1

        vectors = silicon_mod.build_exhaustive_and_packed_test_vectors()
        mx_pk, mx_sc = vectors["mxfp4_packed_131k"]
        nv_pk, nv_sc = vectors["nvfp4_packed_131k"]
        n_pk = len(mx_pk)
        c_mx_pk = (ctypes.c_uint16 * n_pk)(*mx_pk)
        c_mx_sc = (ctypes.c_uint8 * n_pk)(*mx_sc)
        c_mx_out = (ctypes.c_uint64 * n_pk)()
        lib.hdr_mxfp4_unpack4_batch(c_mx_pk, c_mx_sc, c_mx_out, n_pk)

        c_nv_pk = (ctypes.c_uint16 * n_pk)(*nv_pk)
        c_nv_sc = (ctypes.c_uint8 * n_pk)(*nv_sc)
        c_nv_out = (ctypes.c_uint64 * n_pk)()
        lib.hdr_nvfp4_unpack4_batch(c_nv_pk, c_nv_sc, c_nv_out, n_pk)

        mx_pk_err = 0
        nv_pk_err = 0
        for i in range(n_pk):
            if int(c_mx_out[i]) != silicon_mod.mxfp4_ref_unpack4_u64(mx_pk[i], mx_sc[i]):
                mx_pk_err += 1
            if int(c_nv_out[i]) != silicon_mod.nvfp4_ref_unpack4_u64(nv_pk[i], nv_sc[i]):
                nv_pk_err += 1

        split_err = 0
        for sample in (0x00000000, 0x12345678, 0xFEDCBA98, 0xA55A0FF0, 0xFFFFFFFF):
            exp_lo = (
                (sample & 0xF)
                | (((sample >> 8) & 0xF) << 4)
                | (((sample >> 16) & 0xF) << 8)
                | (((sample >> 24) & 0xF) << 12)
            )
            exp_hi = (
                ((sample >> 4) & 0xF)
                | (((sample >> 12) & 0xF) << 4)
                | (((sample >> 20) & 0xF) << 8)
                | (((sample >> 28) & 0xF) << 12)
            )
            if int(lib.hdr_split_low4(sample)) != exp_lo or int(lib.hdr_split_high4(sample)) != exp_hi:
                split_err += 1

        if mx_err != 0 or nv_err != 0 or mx_pk_err != 0 or nv_pk_err != 0 or split_err != 0:
            raise AssertionError(
                f"Header parity mismatch: mx_sc={mx_err}, nv_sc={nv_err}, "
                f"mx_pk={mx_pk_err}, nv_pk={nv_pk_err}, split_half={split_err}"
            )
        return {
            "header": "include/mxfp4_swar_ggml.h",
            "c99_strict_compile": True,
            "mxfp4_scalar_states_tested": 4096,
            "nvfp4_scalar_states_tested": 4096,
            "mxfp4_packed4_blocks_tested": n_pk,
            "nvfp4_packed4_blocks_tested": n_pk,
            "mismatches": 0,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def audit_lean_hostile_mutations() -> Dict[str, Any]:
    """Verify unmutated baseline passes (`rc == 0`) and pure-kernel Lean `decide` rejects 5/5 1-bit SWAR mutations."""
    orig_spec = (HERE / "Mxfp4Spec.lean").read_text(encoding="utf-8")
    minimal_proof_harness = (
        "import Mxfp4Spec\n"
        "namespace Mxfp4MutHarness\nopen Mxfp4SiliconProof\n"
        "set_option maxRecDepth 65536\n"
        "set_option maxHeartbeats 2000000\n"
        "theorem mut_check_mxfp4 :\n"
        "    ∀ (nibble : Fin (2 ^ 4)) (scale : Fin (2 ^ 8)),\n"
        "      (mxfp4SwarUnpack4 ((BitVec.ofFin nibble).zeroExtend 16) (BitVec.ofFin scale)).truncate 16 =\n"
        "      mxfp4ToFp16 (BitVec.ofFin nibble) (BitVec.ofFin scale) := by\n"
        "  decide\n"
        "theorem mut_check_nvfp4 :\n"
        "    ∀ (nibble : Fin (2 ^ 4)) (scale : Fin (2 ^ 8)),\n"
        "      (nvfp4SwarUnpack4 ((BitVec.ofFin nibble).zeroExtend 16) (BitVec.ofFin scale)).truncate 16 =\n"
        "      nvfp4ToFp16 (BitVec.ofFin nibble) (BitVec.ofFin scale) := by\n"
        "  decide\n"
        "end Mxfp4MutHarness\n"
    )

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

        mut_spec_path.write_text(orig_spec, encoding="utf-8")
        base_proc, baseline_sec = run_lean_file(mut_proof_path, timeout_sec=120.0)
        if base_proc.returncode != 0:
            raise AssertionError(
                f"Unmutated ProofsMut.lean baseline failed (rc={base_proc.returncode}):\n"
                f"{base_proc.stdout}\n{base_proc.stderr}"
            )

        for name, target, replacement, c_orig, c_mut in mutations:
            hamming = _popcount_u64(c_orig ^ c_mut)
            if hamming != 1:
                raise AssertionError(f"Mutation {name} must have Hamming distance 1, got {hamming}")
            if orig_spec.count(target) != 1:
                raise AssertionError(
                    f"Mutation target must appear uniquely in Mxfp4Spec.lean ({orig_spec.count(target)}): {target!r}"
                )
            mutated_spec = orig_spec.replace(target, replacement, 1)
            if mutated_spec == orig_spec:
                raise AssertionError(f"Mutation {name} produced identical source.")
            (tmp_dir / "Mxfp4Spec.olean").unlink(missing_ok=True)
            mut_spec_path.write_text(mutated_spec, encoding="utf-8")
            proc, sec = run_lean_file(mut_proof_path, timeout_sec=120.0)
            if proc.returncode == 0:
                raise AssertionError(f"SOUNDNESS FAILURE: Lean accepted mutated SWAR circuit {name}!")
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            low = combined.lower()
            found_cex = (
                ("proved that the proposition" in low and "is false" in low)
                or "evaluated to `false`" in low
                or "counterexample" in low
            )
            if not found_cex:
                raise AssertionError(
                    f"Mutation {name} failed without a kernel decide refutation:\n{combined}"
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
    """Run all deterministic verification layers and return structured JSON summary."""
    t_start = time.perf_counter()
    _remove_stale_root_oleans()
    hygiene = audit_hygiene_and_privacy()
    lean_audit = audit_lean_kernel_and_axioms(max_compile_sec=360.0)
    header_audit = audit_shipped_c_header()
    silicon_audit = silicon_mod.verify_silicon_parity_and_benchmarks()
    mutation_audit = audit_lean_hostile_mutations()
    _remove_stale_root_oleans()
    total_sec = time.perf_counter() - t_start

    return {
        "project": "mxfp4_silicon_proof",
        "status": "PASS",
        "total_elapsed_sec": round(total_sec, 3),
        "hygiene_and_privacy": hygiene,
        "lean_kernel_proof_audit": {
            "lean_version": lean_audit["lean_version"],
            "compile_sec": lean_audit["compile_sec"],
            "spec_compile_sec": lean_audit["spec_compile_sec"],
            "proofs_compile_sec": lean_audit["proofs_compile_sec"],
            "verified_public_theorems": lean_audit["verified_public_theorems"],
            "bv_decide_theorems": lean_audit["bv_decide_theorems"],
            "pure_kernel_theorems": lean_audit["pure_kernel_theorems"],
            "total_theorem_declarations": lean_audit["total_theorem_declarations"],
            "all_axioms_clean": lean_audit["all_axioms_clean"],
        },
        "shipped_c_header_audit": header_audit,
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
