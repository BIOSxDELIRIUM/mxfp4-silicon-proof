"""Time the CPU fallback of mx.dequantize for every fp mode and output dtype.

Run it once with each build on PYTHONPATH and compare the lines. Each cell is the
minimum over `--reps` runs, in milliseconds, for a `--rows` x `--cols` weight.

    PYTHONPATH=<build>/python python3 bench_cpu_dequantize.py <label>
"""
import argparse
import time

import mlx.core as mx


def best_ms(mode, dtype, rows, cols, reps):
    mx.random.seed(0)
    wq, scales = mx.quantize(mx.random.normal(shape=(rows, cols)), mode=mode)
    mx.eval(wq, scales)
    best = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        mx.eval(mx.dequantize(wq, scales, mode=mode, dtype=dtype, stream=mx.cpu))
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("label")
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--cols", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=25)
    args = ap.parse_args()
    cells = [f"{mode}/{name}={best_ms(mode, getattr(mx, name), args.rows, args.cols, args.reps):.1f}"
             for mode in ("mxfp4", "mxfp8", "nvfp4") for name in ("float16", "bfloat16", "float32")]
    print(args.label, mx.__version__, " ".join(cells))


if __name__ == "__main__":
    main()
