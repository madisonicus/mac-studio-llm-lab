# The atlas side of the power work

Copies of the scripts that run on the lab's Mac Studio, taken 2026-11-29. They
live in `/Library/Application Support/lab-heretic/` (root) and
`/Users/heretic/runs/` (the unprivileged lab user).

| File | Runs as | What it does |
|---|---|---|
| `launch.sh` | root | Starts one lab job as a one-shot launchd job under the lab user. Refuses in the first 10 minutes after boot, and with less than 100 GiB free (the floors are exempt). |
| `guard.sh` | root, every 30 s | Stops lab jobs on memory pressure or under 20 GiB free disk, gently: raises both floors, stops the jobs, lowers the floors, then stops them. |
| `pmreader.sh` | root | Writes `powermetrics` at 1-second resolution to hourly files, kept 2 days. The data behind `results/`. |
| `floor.sh` | lab user | The steady floor: `bench/keepwarm.py` at 0.9 duty with 2048 matmuls (about 35–40 W at full power). |
| `floor2.sh` | lab user | The boundary floor as a launchd job (4096 matmuls). Since 2026-11-29 the job runner starts and stops it itself, through `bench/ramp.sh`. |

Related code in `bench/`: `keepwarm.py` (the duty-cycle GPU filler), `ramp.sh`
(the job-boundary ramps, owned by the job runner), `flatload.py` (closed-loop
flattener, not kept), `cpuwarm.py` (CPU filler, not kept: macOS ran it on the
efficiency cores, about 6 W). The fleet repo has the 1-second power exporter
for Grafana (`atlas/bin/atlas-power-facts.py`).
