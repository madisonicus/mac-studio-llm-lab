# Soft start for lab jobs on the Mac Studio (2026-11-28)

The rack's circuit is behind a home GFCI breaker that is shared with three
other circuits. It tripped six times on 2026-11-28, and one trip came within
seconds of a sudden step up in the Mac's draw (see `power/README.md`). These
rules make every lab job raise its load slowly, hold it steady, and lower it
slowly.

## Launcher rules

The lab launcher (one-shot launchd jobs as an unprivileged user) refuses to
start a job when:

- **macOS Low Power Mode is off** (`pmset -g`: `lowpowermode 1` required). Low
  Power Mode is never toggled while a job runs. Leaving it while a job was
  loading caused one trip.
- **The Mac booted less than 10 minutes ago**, so the rack's boot-time inrush and
  a lab job's load never stack after a power cut. (First 20, then 30 minutes;
  shortened, because the rate of change matters, not waiting.)
- **Less than 100 GiB of disk is free** (more for large jobs).

And always:

- **One job at a time**, with no parallel model loads.
- **Eval batches of 4 prompts** (not 16), so each generation burst is smaller.
- A separate guard stops all lab jobs when swap passes 8 GiB or free memory
  drops under 12%.

## The keep-warm floor (`bench/keepwarm.py`)

A small background MLX job runs 2048×2048 fp16 matmuls for a set fraction
("duty") of every 100 ms:

1. **Ramp up:** duty rises linearly from 0 to 50% over 1 minute (first 4 minutes; shortened).
2. **Hold:** 50% duty stays on as a floor while lab jobs start, run and stop.
   The real job then steps up from a warm baseline, not from idle, and the gaps
   between trials (CPU-side search work, model loads) do not drop to idle.
3. **Start the real job** right after the ramp, on top of the floor.
4. **Wind down:** at the end of the queue a stop file makes the duty fall
   linearly to 0 over 2 minutes.

This is the desk-scale version of a GPU power floor plus a ramp-rate limit. It
burns some energy and slows the real job a little, which is the same trade-off
the large operators describe.

## A closed-loop variant that did not help

`bench/flatload.py` reads the Mac's power every second and moves the filler's
duty so that the total heads for a flat target, with the target changing at
most 1 W per second. With Low Power Mode on and a target above the GPU's cap
it made the load *less* steady (see the results). Kept for later tuning.

## Results

Per-second power during the first soft start and the trip analysis:
`power/results/2026-11-28-trips.md`.
