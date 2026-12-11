"""Measure MLX 0.32.5 MXFP4 dequantization and write the 256 × 16 raw-word matrix."""
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from functools import cache
import json
from pathlib import Path
import mlx.core as mx

@cache
def positive_word(word, frac, bias):
    exp, mant = divmod(word, 1 << frac)
    sig = mant + ((1 << frac) if exp else 0)
    return sig * Fraction(2) ** (max(1, exp) - bias - frac)


def oracle(mag, negative, frac, bias):
    inf = (2 * bias + 1) << frac
    if mag is None:
        return inf + (1 << (frac - 1))
    # The virtual successor of max-finite is 2^(bias+1), even at the overflow tie.
    upper = bisect_left(range(inf), mag, key=lambda w: positive_word(w, frac, bias))
    adjacent = (max(0, upper - 1), upper)
    word = min(adjacent, key=lambda w: (abs(positive_word(w, frac, bias) - mag), w % 2))
    return word + negative * (inf + (1 << frac))


def measure(device, dtype, cast_to_half=False):
    with mx.stream(device):
        packed = mx.array([[0x76543210, 0xfedcba98] * 2] * 256, mx.uint32)
        scales = mx.array([[s] for s in range(256)], mx.uint8)
        out = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4", dtype=dtype)
        if cast_to_half:
            out = out.astype(mx.float16)
        words = out.view(mx.uint16 if out.dtype == mx.float16 else mx.uint32).tolist()
        assert all(row[:16] == row[16:] for row in words)
        return words


def main():
    assert mx.__version__ == "0.32.5" and mx.metal.is_available()
    cpu = measure(mx.cpu, mx.float16)
    gpu = measure(mx.gpu, mx.float32)
    fixed = measure(mx.cpu, mx.float32, cast_to_half=True)
    counts, rows = Counter(), []
    for s in range(256):
        for n in range(16):
            mag = None if s == 255 else (0, 1, 2, 3, 4, 6, 8, 12)[n % 8] * Fraction(2) ** (s - 128)
            exact = "NaN" if mag is None else ("-" if n >= 8 else "") + str(mag)
            h, f = oracle(mag, n >= 8, 10, 15), oracle(mag, n >= 8, 23, 127)
            c, g, fix = cpu[s][n], gpu[s][n], fixed[s][n]
            assert fix == h and (s < 255 or (c == h and g == f)), (s, n)
            if c != h:
                if (h & 0x7fff) == 0 and c == 0x7e00:
                    counts["zero_to_nan"] += 1
                elif (h & 0x7fff) == 0x7800 and c == (h | 0x7c00):
                    counts["overflow"] += 1
                else:
                    assert 0 < (h & 0x7fff) < 1024 and c == (h & 0x8000), (s, n)
                    counts["underflow"] += 1
            if g != f:
                assert (f & 0x7fffffff) and g == (f & 0x80000000), (s, n)
                counts[f"gpu_scale_{s}"] += 1
                counts["gpu_subnormal" if (f & 0x7fffffff) < 1 << 23 else "gpu_normal"] += 1
            rows.append([s, n, exact, h, c, f, g, fix])
    assert counts == dict(zero_to_nan=224, overflow=2, underflow=18, gpu_scale_0=14,
                          gpu_scale_1=2, gpu_subnormal=8, gpu_normal=8), counts
    matrix = dict(mlx=mx.__version__, chip=mx.device_info()["device_name"], shape=[256, 16],
                  columns="scale nibble exact ref16 cpu16 ref32 gpu32 fix16".split(), counts=counts, rows=rows)
    path = Path(__file__).parent / "artifacts" / "mlx_0325_4096_matrix.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(matrix, separators=(",", ":"), allow_nan=False) + "\n")
    print(matrix["chip"], "MLX", mx.__version__, dict(counts))
    for name, i, j in (("CPU FP16", 4, 3), ("GPU FP32", 6, 5), ("Promoted FP16", 7, 3)):
        bad = [r[0] for r in rows if r[i] != r[j]]
        print(f"{name} {sum(s < 255 for s in bad)}/4080 finite, {len(bad)}/4096 total")

if __name__ == "__main__":
    main()
