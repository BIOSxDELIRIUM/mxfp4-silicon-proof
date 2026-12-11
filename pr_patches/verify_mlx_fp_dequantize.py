"""Check mx.dequantize on every (element code, scale byte) state against exact rounding.

Modes mxfp4, mxfp8 and nvfp4 are decoded on each device and float dtype. The raw
IEEE words are compared with a Fraction oracle that rounds the exact product
once, ties to even. mxfp4 float16 is also measured through mx.vmap, which runs
the ops-level fallback on every stream. The script runs on any MLX build that
PYTHONPATH selects.

    python3 verify_mlx_fp_dequantize.py --expect stock      # MLX 0.32.5 as released
    python3 verify_mlx_fp_dequantize.py --expect patched    # with the float32 patch
"""
from fractions import Fraction
import argparse
import json
import sys

import mlx.core as mx

FORMATS = {  # dtype name -> (fraction bits, exponent bias, word bits)
    "float16": (10, 15, 16),
    "bfloat16": (7, 127, 16),
    "float32": (23, 127, 32),
    "float64": (52, 1023, 64),
}
E2M1 = (0, Fraction(1, 2), 1, Fraction(3, 2), 2, 3, 4, 6)
# Mismatch counts of the ops-level fallback for a float16 output. Every other CPU cell is 0.
CPU_FLOAT16 = {"stock": {"mxfp4": 244, "mxfp8": 1350}, "patched": {"mxfp4": 0, "mxfp8": 0}}


def round_half_even(q):
    n, r = divmod(q.numerator, q.denominator)
    return n + (2 * r > q.denominator or (2 * r == q.denominator and n % 2 == 1))


def encode(value, fmt):
    """IEEE word of `value`: a (negative, magnitude) pair, or None for NaN."""
    frac, bias, bits = FORMATS[fmt]
    inf = (2 * bias + 1) << frac
    if value is None:
        return inf | (1 << (frac - 1))
    negative, mag = value
    sign = int(negative) << (bits - 1)
    if mag == 0:
        return sign
    e = mag.numerator.bit_length() - mag.denominator.bit_length()
    e -= Fraction(2) ** e > mag  # floor(log2(mag))
    binade = max(e, 1 - bias)
    # The significand keeps its leading bit, so a rounding carry moves up a binade.
    word = ((binade + bias - 1) << frac) + round_half_even(mag / Fraction(2) ** (binade - frac))
    return sign + min(word, inf)


def e4m3(byte):
    """OCP FP8 E4M3 value as (negative, magnitude), or None for NaN."""
    v, e, m = byte & 127, (byte & 127) >> 3, byte & 7
    if v == 127:
        return None
    mag = Fraction(m, 512) if e == 0 else (1 + Fraction(m, 8)) * Fraction(2) ** (e - 7)
    return bool(byte >> 7), mag


def exact(mode, element, scale):
    """Exact value of one state, or None when the element or the scale is NaN."""
    el = e4m3(element) if mode == "mxfp8" else (element >= 8, Fraction(E2M1[element % 8]))
    if mode == "nvfp4":
        sc = e4m3(scale)
    else:
        sc = None if scale == 255 else (False, Fraction(2) ** (scale - 127))
    if el is None or sc is None:
        return None
    return el[0] ^ sc[0], el[1] * sc[1]


def measure(mode, device, dtype, vmap=False):
    """Raw output words in (scale, element) order, or None with the reason."""
    if mode == "mxfp8":  # eight groups of 32 bytes hold all 256 element codes
        packed = [[int.from_bytes(bytes(range(32 * g + 4 * i, 32 * g + 4 * i + 4)), "little")
                   for g in range(8) for i in range(8)]] * 256
        scales, params, per_scale = [[s] * 8 for s in range(256)], dict(group_size=32, bits=8), 256
    else:
        group = 16 if mode == "nvfp4" else 32
        packed = [[0x76543210, 0xFEDCBA98] * (group // 16)] * 256
        scales, params, per_scale = [[s] for s in range(256)], dict(group_size=group, bits=4), 16
    with mx.stream(device):
        w, s = mx.array(packed, mx.uint32), mx.array(scales, mx.uint8)
        kwargs = dict(mode=mode, dtype=getattr(mx, dtype), **params)
        if vmap:  # one call for each scale byte
            out = mx.vmap(lambda a, b: mx.dequantize(a, b, **kwargs))(w[:, None], s[:, None])[:, 0]
        else:
            out = mx.dequantize(w, s, **kwargs)
        if out.dtype != getattr(mx, dtype):
            return None, f"returned {out.dtype}"
        rows = out.view({16: mx.uint16, 32: mx.uint32, 64: mx.uint64}[FORMATS[dtype][2]]).tolist()
    # An mxfp4 row holds the 16 codes twice. Every other row holds each code once.
    assert all(row[i] == row[i % per_scale] for row in rows for i in range(len(row)))
    return [w for row in rows for w in row[:per_scale]], None


def classify(mode, dtype, words):
    """Mismatches as (scale, element, want, got). A NaN state passes with any NaN."""
    frac, bias, bits = FORMATS[dtype]
    inf, mag_mask = (2 * bias + 1) << frac, (1 << (bits - 1)) - 1
    per_scale = 256 if mode == "mxfp8" else 16
    bad, kinds = [], {}
    for i, got in enumerate(words):
        scale, element = divmod(i, per_scale)
        value = exact(mode, element, scale)
        want = encode(value, dtype)
        if (got & mag_mask) > inf if value is None else got == want:
            continue
        g, w = got & mag_mask, want & mag_mask
        kind = ("nan_lost" if value is None else
                "zero_to_nan" if g > inf and w == 0 else
                "early_overflow" if g == inf and w < inf else
                "subnormal_to_zero" if g == 0 and 0 < w < (1 << frac) else
                "normal_to_zero" if g == 0 else "other")
        kinds[kind] = kinds.get(kind, 0) + 1
        bad.append([scale, element, want, got])
    return bad, kinds


def fingerprint(words):
    """Polynomial hash of float16 words mod 2^61 - 1. Every NaN counts as 0x7e00."""
    h = 0
    for w in words:
        h = (h * 1000003 + (0x7E00 if (w & 0x7FFF) > 0x7C00 else w)) % ((1 << 61) - 1)
    return h


def quantizer_probe(devices):
    """Nonzero float16 outputs for small blocks that go through mx.quantize first."""
    rows = []
    for mode, amax in (("mxfp8", 1e-5), ("mxfp8", 3e-5), ("mxfp4", 1.5e-7), ("mxfp4", 1e-6)):
        mx.random.seed(0)
        q, s = mx.quantize(mx.random.uniform(-amax, amax, shape=(4, 32)), mode=mode)
        row = dict(mode=mode, amax=amax, scale_bytes=sorted(set(s.reshape(-1).tolist())))
        for dev, device in devices:
            out = mx.dequantize(q, s, mode=mode, dtype=mx.float16, stream=device)
            row[f"{dev}_nonzero"] = int(mx.sum(out != 0, stream=device).item())
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--expect", choices=sorted(CPU_FLOAT16), help="assert the CPU counts of this build")
    ap.add_argument("--json", help="write the measurement to this path")
    args = ap.parse_args()
    devices = [("cpu", mx.cpu)] + ([("gpu", mx.gpu)] if mx.metal.is_available() else [])
    result = dict(mlx=mx.__version__, chip=mx.device_info().get("device_name"), expect=args.expect, cells=[])
    words, failures = {}, []
    for mode in ("mxfp4", "mxfp8", "nvfp4"):
        for dev, device in devices:
            for dtype in FORMATS:
                if dev == "gpu" and dtype == "float64":
                    continue  # Metal has no float64
                measured, why = measure(mode, device, dtype)
                cell = dict(mode=mode, device=dev, dtype=dtype)
                if measured is None:
                    cell["skipped"] = why
                    print(f"{mode:6} {dev} {dtype:9} skipped: {why}")
                else:
                    bad, kinds = classify(mode, dtype, measured)
                    words[mode, dev, dtype] = measured, bad
                    cell.update(states=len(measured), mismatches=len(bad), kinds=kinds,
                                scales=sorted({b[0] for b in bad}))
                    print(f"{mode:6} {dev} {dtype:9} {len(bad):5}/{len(measured)} {kinds or ''}")
                    if args.expect and dev == "cpu":
                        want = CPU_FLOAT16[args.expect].get(mode, 0) if dtype == "float16" else 0
                        if len(bad) != want:
                            failures.append(f"{mode} cpu {dtype}: {len(bad)} mismatches, expected {want}")
                result["cells"].append(cell)
    for dev, device in devices:  # the same fallback under a transform; FromFP8 has no vmap
        bad, kinds = classify("mxfp4", "float16", measure("mxfp4", device, "float16", vmap=True)[0])
        result["cells"].append(dict(mode="mxfp4", device=dev, dtype="float16", via="vmap",
                                    states=4096, mismatches=len(bad), kinds=kinds))
        print(f"mxfp4  {dev} float16 via vmap {len(bad):5}/4096 {kinds or ''}")
        if args.expect and dev == "cpu" and len(bad) != CPU_FLOAT16[args.expect]["mxfp4"]:
            failures.append(f"mxfp4 cpu float16 via vmap: {len(bad)} mismatches")
    columns = [(d, t) for t in ("float16", "float32") for d, _ in devices]
    result["mxfp4_columns"] = ["scale", "nibble"] + [f"ref_{t}" for t in ("float16", "float32")] + [
        f"{d}_{t}" for d, t in columns]
    result["mxfp4_rows"] = [
        [i // 16, i % 16] + [encode(exact("mxfp4", i % 16, i // 16), t) for t in ("float16", "float32")]
        + [words["mxfp4", d, t][0][i] for d, t in columns] for i in range(4096)]
    result["mxfp8_cpu_float16_mismatches"] = words["mxfp8", "cpu", "float16"][1]
    result["mxfp8_float16_fingerprint"] = dict(
        ref=fingerprint(encode(exact("mxfp8", i % 256, i // 256), "float16") for i in range(65536)),
        **{dev: fingerprint(words["mxfp8", dev, "float16"][0]) for dev, _ in devices})
    result["quantizer_probe"] = quantizer_probe(devices)
    for row in result["quantizer_probe"]:
        print("quantizer", row)
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    for line in failures:
        print("FAIL", line)
    if args.expect and not failures:
        print(f"PASS every CPU cell matches the '{args.expect}' counts")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
