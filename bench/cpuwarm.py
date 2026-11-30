"""CPU synthetic load: duty-cycled busy loops on N processes, no GPU.

  python cpuwarm.py STOP_FILE --procs 16 --target-file F [--rate 0.01] [--down 300]

Each process spins for a fraction ("duty") of every 100 ms. The duty follows the
level in --target-file (0..1), moving at most --rate per second. STOP_FILE ramps
it to 0 over --down seconds, then all processes exit. A GPU filler shares the
GPU with the real job and slows it; this one uses CPU cores the job leaves idle.
"""
import argparse
import multiprocessing as mp
import os
import time


def worker(a):
    period, duty, hold, last, stop_at = 0.1, 0.0, 0.0, 0.0, None
    while True:
        now = time.monotonic()
        if stop_at is None and os.path.exists(a.stop_file):
            stop_at, stop_duty = now, duty
        if stop_at is not None:
            duty = stop_duty * max(0.0, 1 - (now - stop_at) / a.down)
            if duty <= 0:
                return
        else:
            if now - last >= 1.0:
                last = now
                try:
                    hold = max(0.0, min(1.0, float(open(a.target_file).read().strip())))
                except (OSError, ValueError):
                    pass
            step = a.rate * period
            duty += max(-step, min(step, hold - duty))
        end = now + duty * period
        x = 0
        while time.monotonic() < end:
            x += 1
        rest = period - (time.monotonic() - now)
        if rest > 0:
            time.sleep(rest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stop_file")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--target-file", required=True)
    ap.add_argument("--rate", type=float, default=0.01)
    ap.add_argument("--down", type=float, default=300)
    a = ap.parse_args()
    ps = [mp.Process(target=worker, args=(a,)) for _ in range(a.procs)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()


if __name__ == "__main__":
    main()
