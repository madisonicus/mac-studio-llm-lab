"""Soft start for the GPU: ramp a steady background load up, hold it, ramp it down.

  python keepwarm.py STOP_FILE [--target 0.5] [--ramp 180] [--down 90] [--target-file F] [--rate 0.02] [--size 2048]

Runs small MLX matmuls for a fraction ("duty") of every 100 ms. The duty rises
linearly from 0 to --target over --ramp seconds, stays there while other GPU
jobs start and stop (they then step up from a warm baseline, not from idle),
and falls to 0 over --down seconds once STOP_FILE exists. Made for a circuit
that trips on fast surges, not on steady draw, in either direction.

With --target-file, the hold level is read from that file (a duty 0..0.95)
once a second, and the duty moves toward it at no more than --rate per
second. A guard uses this to raise the floor before it stops a job, so the
job's draw is covered, and to lower it slowly afterwards.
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
    ap.add_argument("--target-file", default="")
    ap.add_argument("--rate", type=float, default=0.02, help="max duty change per second after the ramp")
    ap.add_argument("--size", type=int, default=2048, help="matrix side; larger draws more power per duty")
    a = ap.parse_args()
    x = mx.random.normal((a.size, a.size), dtype=mx.float16)
    mx.eval(x)
    period = 0.1
    t0 = time.monotonic()
    stop_at = None
    duty = 0.0
    hold = a.target
    last_read = 0.0
    while True:
        now = time.monotonic()
        if stop_at is None and os.path.exists(a.stop_file):
            stop_at, stop_duty = now, duty
        if stop_at is not None:
            duty = stop_duty * max(0.0, 1 - (now - stop_at) / a.down)
            if duty <= 0:
                break
        elif now - t0 < a.ramp:
            duty = min(a.target, a.target * (now - t0) / a.ramp)
        else:
            if a.target_file and now - last_read >= 1.0:
                last_read = now
                try:
                    hold = max(0.0, min(0.95, float(open(a.target_file).read().strip())))
                except (OSError, ValueError):
                    pass
            step = a.rate * period
            duty = duty + max(-step, min(step, hold - duty))
        busy_until = now + duty * period
        while time.monotonic() < busy_until:
            mx.eval(x @ x)
        rest = period - (time.monotonic() - now)
        if rest > 0:
            time.sleep(rest)


if __name__ == "__main__":
    main()
