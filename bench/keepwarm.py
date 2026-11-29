"""Soft start for the GPU: ramp a steady background load up, hold it, ramp it down.

  python keepwarm.py STOP_FILE [--target 0.5] [--ramp 180] [--down 90]

Runs small MLX matmuls for a fraction ("duty") of every 100 ms. The duty rises
linearly from 0 to --target over --ramp seconds, stays there while other GPU
jobs start and stop (they then step up from a warm baseline, not from idle),
and falls to 0 over --down seconds once STOP_FILE exists. Made for a circuit
that trips on fast surges, not on steady draw.
"""
import argparse
import os
import time

import mlx.core as mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stop_file")
    ap.add_argument("--target", type=float, default=0.5)
    ap.add_argument("--ramp", type=float, default=180)
    ap.add_argument("--down", type=float, default=90)
    a = ap.parse_args()
    x = mx.random.normal((2048, 2048), dtype=mx.float16)
    mx.eval(x)
    period = 0.1
    t0 = time.monotonic()
    stop_at = None
    while True:
        now = time.monotonic()
        if stop_at is None and os.path.exists(a.stop_file):
            stop_at = now
        if stop_at is None:
            duty = min(a.target, a.target * (now - t0) / a.ramp)
        else:
            duty = a.target * max(0.0, 1 - (now - stop_at) / a.down)
            if duty <= 0:
                break
        busy_until = now + duty * period
        while time.monotonic() < busy_until:
            mx.eval(x @ x)
        rest = period - (time.monotonic() - now)
        if rest > 0:
            time.sleep(rest)


if __name__ == "__main__":
    main()
