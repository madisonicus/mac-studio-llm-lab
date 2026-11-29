"""Closed-loop power flattener for one Mac: keep total draw on a flat plateau.

  python flatload.py POWER_FILE STOP_FILE --plateau 60 [--rate 5] [--ramp 180] [--down 180]

A small Firefly. Every 100 ms the filler runs MLX matmuls for a fraction
("duty") of the time. Once a second it reads the Mac's measured power (the last
"Combined Power" line of POWER_FILE, written by `powermetrics -o` as root) and
moves the duty so that total power heads for the target:

- Start: the target rises from the measured idle power to --plateau at
  --rate W/s at most (default 5 W/s), so the start is one slow ramp.
- Run: when the real job bursts, the filler backs off; when the job pauses,
  the filler takes over. Total stays near the plateau instead of following
  the job.
- End: once STOP_FILE exists, the target falls to idle at --rate W/s, then
  the filler exits.

Limits: power is read once a second, so changes inside one second are not
seen; a job burst bigger than the filler's share still shows through.
"""
import argparse
import os
import time

import mlx.core as mx


def read_power(path, default):
    """Last "Combined Power (CPU + GPU + ANE): N mW" line of a `powermetrics -o` file, in W."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8000))
            tail = f.read().decode(errors="replace")
        hits = [l for l in tail.splitlines() if l.startswith("Combined Power")]
        return float(hits[-1].split(":")[1].split()[0]) / 1000 if hits else default
    except (OSError, ValueError, IndexError):
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("power_file")
    ap.add_argument("stop_file")
    ap.add_argument("--plateau", type=float, default=60.0)
    ap.add_argument("--rate", type=float, default=5.0, help="max change of the target, W per second")
    ap.add_argument("--gain", type=float, default=0.004, help="duty change per watt of error per second")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    x = mx.random.normal((2048, 2048), dtype=mx.float16)
    mx.eval(x)
    period = 0.1
    duty = 0.0
    p0 = read_power(a.power_file, 5.0)
    target = p0
    stopping = False
    last = time.monotonic()
    log = open(a.log, "a") if a.log else None
    while True:
        now = time.monotonic()
        if now - last >= 1.0:
            last = now
            p = read_power(a.power_file, target)
            if not stopping and os.path.exists(a.stop_file):
                stopping = True
            goal = p0 if stopping else a.plateau
            step = max(-a.rate, min(a.rate, goal - target))
            target += step
            # proportional control on the filler's duty, itself rate-limited
            d_change = max(-0.05, min(0.05, a.gain * (target - p)))
            duty = max(0.0, min(0.95, duty + d_change))
            if log:
                log.write(f"{time.time():.0f} power={p:.1f} target={target:.1f} duty={duty:.3f}\n")
                log.flush()
            if stopping and abs(target - p0) < 0.5 and duty <= 0.01:
                break
        busy_until = now + duty * period
        while time.monotonic() < busy_until:
            mx.eval(x @ x)
        rest = period - (time.monotonic() - now)
        if rest > 0:
            time.sleep(rest)


if __name__ == "__main__":
    main()
