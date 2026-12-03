# Soft start for lab jobs on the Mac Studio (2026-11-28)

The rack's circuit is behind a GFCI breaker that is shared with three
other circuits. It tripped six times on 2026-11-28, and one trip came within
seconds of a sudden step up in the Mac's draw (see `power/README.md`). These
rules make every lab job raise its load slowly, hold it steady, and lower it
slowly.

## Launcher rules

The lab launcher (one-shot launchd jobs as an unprivileged user) refuses to
start a job when:

- **(Until 2026-11-29) macOS Low Power Mode was off.** The owner lifted this rule on
  2026-11-29. Low Power Mode is still never toggled while a job runs. Leaving it
  while a job was loading caused one trip. The switch on 2026-11-29 was done at
  idle (1.2 W before and after, no step).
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

## Every stop is gentle, not only the planned end

Up and down are both sensitive moves. So nothing stops GPU work at once:

- **The floor never stops abruptly.** It reads its hold level from a file
  (`runs/floor.target`) and moves toward it at most 0.02 duty per second; a
  stop file makes it ramp down over 2 minutes.
- **Memory guard:** before it stops a job, it raises the floor to 0.9 duty so
  the floor covers the job's draw (about 20 s), stops the job, lowers the floor
  back to 0.5 (about 20 s), then lets the floor ramp down over 2 minutes.
- **Between experiments in the queue:** the floor stays on, so the gap between
  one job ending and the next starting does not drop to idle.
- **End of the queue:** the floor ramps down over 2 minutes.
- **Switching floor versions** is done as a crossfade: the new floor ramps up
  over 2 minutes while the old one ramps down over the same 2 minutes.

## At full power (Low Power Mode off, from 2026-11-29)

Measured on 2026-11-29:

- The floor (2048×2048 matmuls) gives about 35–40 W at 0.9 duty, and it is held
  there. It was ramped up at 0.01 duty per second.
- A 27B search trial draws about 115–120 W in total, and takes 157 s (5.5 min
  in Low Power Mode).
- **Job start is still a step:** when experiment 3 loaded, power went from 41 to
  114 to 161 W in 2 seconds. The floor covers only a third of a trial's draw.
- The guard now raises the floor to 0.95 before a stop and goes back to 0.9.
- **Second floor, `floor2`** (`keepwarm.py --size 4096`, at most 0.005 duty per
  second). Held steady under a search, it costs too much speed for little gain:

  | floor2 duty | trial time | power in a trial's phases |
  |---|---|---|
  | 0 | 157 s | about 115–125 W, short dips |
  | 0.3 | not timed | 125 / 165 / 95 W |
  | 0.6 | 262 s (+67%) | 130 / 165 / 108 W |

  The fillers share the GPU with the job, so they slow it, and they add to the
  peaks instead of filling the gaps.
- So floor2 works only at job boundaries (`bench/ramp.sh`, sourced by the
  job wrappers): it goes to 0.9 for 200 s before a job starts, goes down to 0
  once a search is warm (240 s), goes back to 0.9 when the last trial starts,
  and goes down to 0 after the job. During an eval it stays at 0.9. Each
  change is logged in `runs/ramp.log`.
- **The job runner owns floor2** (owner decision, 2026-11-29). It starts floor2 when none
  runs, and stops it once it has ramped down, unless a newer job has taken it
  over. Before this, floor2 was a separate job: twice it was not running when an
  eval started (it had exited after a ramp-down, and a restart was refused by
  the disk rule). The floors are now exempt from the launcher's disk rule.
- The guard sets floor2 to 0.9 with the floor before a stop, then to 0, and
  touches `floor2.stop` at the end.

## A closed-loop variant that did not help

`bench/flatload.py` reads the Mac's power every second and moves the filler's
duty so that the total heads for a flat target, with the target changing at
most 1 W per second. With Low Power Mode on and a target above the GPU's cap
it made the load *less* steady (see the results). Kept for later tuning.

## Results

Per-second power during the first soft start and the trip analysis:
`power/results/2026-11-28-trips.md`.
