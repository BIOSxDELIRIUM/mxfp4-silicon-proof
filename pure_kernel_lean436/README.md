# Pure-Kernel Lean 4.36.0 Proofs (Zero `bv_decide` / Zero SAT Reflection)

This self-contained Lake package upgrades all 24 public theorems across `Proofs.lean`, `ExtendedProofs.lean`, and `Mxfp4Swar32Proof.lean` to **pure Lean 4.36.0 kernel verification** without `Std.Tactic.BVDecide` or any LRAT reflection axioms (`_native.bv_decide.ax_*`).

- **Toolchain:** `leanprover/lean4:v4.36.0` (zero external dependencies)
- **Axioms:** strictly standard Lean kernel axioms (`[propext, Classical.choice, Quot.sound]`, or `[propext, Quot.sound]`) across all 24 public theorems
- **Strictness:** `warningAsError = true`, `autoImplicit = false`, `relaxedAutoImplicit = false`, `0` `sorry`, `0` `native_decide`, `0` custom axioms
- **Proof structure:** algebraic `packFp16x4` / `packFp16x2` lane homomorphisms reducing 64-bit / 32-bit SWAR bit-identity theorems to finite per-lane `Fin` kernel reduction (`decide`)

The repository root continues to keep the original Lean 4.33.1 `bv_decide` suite and `verify_all.py` hardware + mutation harness untouched.

## Build & Verify

```sh
cd pure_kernel_lean436
lake build
```
