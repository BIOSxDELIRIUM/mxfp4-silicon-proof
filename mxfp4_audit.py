#!/usr/bin/env python3
"""One-command bit-exact OCP MXFP4 / MXFP8 / NVFP4 auditor for Apple MLX.

Run without installation on any Apple Silicon Mac with MLX installed:
    curl -fsSL https://raw.githubusercontent.com/BIOSxDELIRIUM/mxfp4-silicon-proof/main/mxfp4_audit.py | python3 -

Or install via pip:
    pip install "git+https://github.com/BIOSxDELIRIUM/mxfp4-silicon-proof.git"
    mxfp4-audit
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from functools import cache
import json
import sys
from typing import Any, Dict, List, Optional, Tuple


@cache
def _positive_word(word: int, frac: int, bias: int) -> Fraction:
    exp, mant = divmod(word, 1 << frac)
    sig = mant + ((1 << frac) if exp else 0)
    return sig * Fraction(2) ** (max(1, exp) - bias - frac)


@cache
def _exact_fp16_word(mag: Optional[Fraction], negative: bool) -> int:
    frac, bias = 10, 15
    inf = (2 * bias + 1) << frac
    if mag is None:
        return inf + (1 << (frac - 1))
    upper = bisect_left(range(inf), mag, key=lambda w: _positive_word(w, frac, bias))
    adjacent = (max(0, upper - 1), upper)
    word = min(adjacent, key=lambda w: (abs(_positive_word(w, frac, bias) - mag), w % 2))
    return word + (1 if negative else 0) * (inf + (1 << frac))


def _e2m1_values() -> List[Tuple[Fraction, bool]]:
    mags = [Fraction(x, 2) for x in (0, 1, 2, 3, 4, 6, 8, 12)]
    return [(mags[n % 8], n >= 8) for n in range(16)]


def _e4m3_values() -> List[Tuple[Optional[Fraction], bool]]:
    vals: List[Tuple[Optional[Fraction], bool]] = []
    for code in range(256):
        neg = code >= 128
        mag_code = code & 0x7F
        if mag_code == 0x7F:
            vals.append((None, neg))
        elif mag_code < 8:
            vals.append((Fraction(mag_code, 512), neg))
        else:
            exp = (mag_code >> 3) - 7
            mant = mag_code & 7
            vals.append(((1 + Fraction(mant, 8)) * (Fraction(2) ** exp), neg))
    return vals


def _compare_fp16(observed: List[List[int]], values: List[Tuple[Optional[Fraction], bool]]) -> Dict[str, Any]:
    counts: Counter[str] = Counter()
    examples: List[Dict[str, Any]] = []
    n_codes = len(values)
    for s in range(256):
        scale_val = None if s == 255 else Fraction(2) ** (s - 127)
        for code in range(n_codes):
            mag, neg = values[code]
            if scale_val is None or mag is None:
                ref = 0x7E00
                is_nan_ref = True
            else:
                ref = _exact_fp16_word(mag * scale_val, neg)
                is_nan_ref = False
            got = observed[s][code]
            got_is_nan = (got & 0x7FFF) > 0x7C00
            if is_nan_ref:
                ok = got_is_nan
            else:
                ok = got == ref
            if not ok:
                if not is_nan_ref and (ref & 0x7FFF) == 0 and got_is_nan:
                    kind = "zero_to_nan"
                elif not is_nan_ref and (ref & 0x7FFF) < 0x7C00 and (got & 0x7FFF) == 0x7C00:
                    kind = "early_overflow"
                elif not is_nan_ref and 0 < (ref & 0x7FFF) < 1024 and (got & 0x7FFF) == 0:
                    kind = "subnormal_to_zero"
                else:
                    kind = "other"
                counts[kind] += 1
                if len(examples) < 3:
                    examples.append(
                        {"scale": s, "code": code, "kind": kind, "expected_hex": f"0x{ref:04x}", "observed_hex": f"0x{got:04x}"}
                    )
    return {
        "states": 256 * n_codes,
        "mismatches": sum(counts.values()),
        "breakdown": dict(counts),
        "examples": examples,
    }


def run_audit(include_mxfp8: bool = True) -> Dict[str, Any]:
    import mlx.core as mx  # type: ignore

    has_gpu = bool(mx.metal.is_available())
    device_name = mx.device_info().get("device_name", "unknown") if hasattr(mx, "device_info") else "unknown"
    results: Dict[str, Any] = {
        "mlx_version": mx.__version__,
        "device": device_name,
        "metal_available": has_gpu,
        "checks": {},
    }

    fp4_packed = mx.array([[0x76543210, 0xFEDCBA98] * 2] * 256, dtype=mx.uint32)
    fp4_scales = mx.array([[s] for s in range(256)], dtype=mx.uint8)
    e2m1 = _e2m1_values()

    def _run_mxfp4(stream: Any, via_vmap: bool = False) -> List[List[int]]:
        if via_vmap:
            fn = mx.vmap(lambda w, sc: mx.dequantize(w, sc, mode="mxfp4", dtype=mx.float16, stream=stream))
            out = fn(fp4_packed[:, None, :], fp4_scales[:, None, :])
            return [row[0][:16] for row in out.view(mx.uint16).tolist()]
        out = mx.dequantize(fp4_packed, fp4_scales, mode="mxfp4", dtype=mx.float16, stream=stream)
        return [row[:16] for row in out.view(mx.uint16).tolist()]

    results["checks"]["mxfp4_cpu_fp16"] = _compare_fp16(_run_mxfp4(mx.cpu), e2m1)
    results["checks"]["mxfp4_cpu_fp16_vmap"] = _compare_fp16(_run_mxfp4(mx.cpu, via_vmap=True), e2m1)
    if has_gpu:
        results["checks"]["mxfp4_gpu_fp16"] = _compare_fp16(_run_mxfp4(mx.gpu), e2m1)
        results["checks"]["mxfp4_gpu_fp16_vmap"] = _compare_fp16(_run_mxfp4(mx.gpu, via_vmap=True), e2m1)

    if include_mxfp8:
        row_u32 = [
            (b | ((b + 1) << 8) | ((b + 2) << 16) | ((b + 3) << 24))
            for b in range(0, 256, 4)
        ]
        fp8_packed = mx.array([row_u32] * 256, dtype=mx.uint32)
        fp8_scales = mx.array([[s] * 8 for s in range(256)], dtype=mx.uint8)
        e4m3 = _e4m3_values()
        out8_cpu = mx.dequantize(fp8_packed, fp8_scales, mode="mxfp8", dtype=mx.float16, stream=mx.cpu)
        results["checks"]["mxfp8_cpu_fp16"] = _compare_fp16(out8_cpu.view(mx.uint16).tolist(), e4m3)
        if has_gpu:
            out8_gpu = mx.dequantize(fp8_packed, fp8_scales, mode="mxfp8", dtype=mx.float16, stream=mx.gpu)
            results["checks"]["mxfp8_gpu_fp16"] = _compare_fp16(out8_gpu.view(mx.uint16).tolist(), e4m3)

    # Check nvfp4 global_scale output dtype preservation on CPU
    w_nv = mx.zeros((1, 4), dtype=mx.uint32)
    s_nv = mx.zeros((1, 2), dtype=mx.uint8)
    gs = mx.array(1.0)
    dtype_mismatches: List[str] = []
    for dt in (mx.float16, mx.bfloat16, mx.float32):
        got_dt = mx.dequantize(w_nv, s_nv, mode="nvfp4", global_scale=gs, dtype=dt, stream=mx.cpu).dtype
        if got_dt != dt:
            dtype_mismatches.append(f"requested={dt} got={got_dt}")
    results["checks"]["nvfp4_cpu_global_scale_dtype"] = {
        "states": 3,
        "mismatches": len(dtype_mismatches),
        "details": dtype_mismatches,
    }

    total_mismatches = sum(c["mismatches"] for c in results["checks"].values())
    results["total_mismatches"] = total_mismatches
    results["status"] = "PASS" if total_mismatches == 0 else "FAULTS_DETECTED"
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bit-exact OCP MXFP4/MXFP8/NVFP4 auditor for Apple MLX.")
    parser.add_argument("--fast", action="store_true", help="Skip the 65,536-state mxfp8 sweep.")
    parser.add_argument("--json", action="store_true", help="Output raw JSON report.")
    args = parser.parse_args(argv)

    try:
        report = run_audit(include_mxfp8=not args.fast)
    except ModuleNotFoundError:
        sys.stderr.write(
            "error: mlx is not installed in this Python environment.\n"
            "Run with your mlx venv python, or zero-setup via uvx:\n"
            '  uvx --from "git+https://github.com/BIOSxDELIRIUM/mxfp4-silicon-proof.git" --with mlx mxfp4-audit\n'
        )
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"mxfp4-audit · MLX {report['mlx_version']} · {report['device']}")
        print("-" * 72)
        for name, item in report["checks"].items():
            mark = "OK  " if item["mismatches"] == 0 else "FAIL"
            extra = item.get("breakdown") or item.get("details") or ""
            print(f"[{mark}] {name:30s} {item['mismatches']:5d}/{item['states']:<6d} {extra}")
        print("-" * 72)
        if report["total_mismatches"] > 0:
            print(f"STATUS: {report['status']} ({report['total_mismatches']} bit/dtype faults)")
            print("Why: MLX computes E8M0 scale 2^(s-127) directly in float16: 0*2^16 -> NaN, 0.5*2^16 -> inf (should be 32768), subnormals -> 0.")
            print("Fix (+6/-4 LOC in mlx/ops.cpp): https://github.com/BIOSxDELIRIUM/mxfp4-silicon-proof/blob/main/pr_patches/mlx_0325_mxfp4_cpu_fp32_promotion.patch")
            print("Interactive fault map:          https://biosxdelirium.github.io/mxfp4-silicon-proof/")
        else:
            print("STATUS: PASS (0 mismatches against exact IEEE-754 Binary16 RNE oracle)")
    return 0 if report["total_mismatches"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
