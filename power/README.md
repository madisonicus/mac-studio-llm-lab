# Smoothing AI training power: from gigawatt sites to one Mac Studio

Research note, 2026-11-29. Web research; sources dated inline. Home case study numbers are measured on our Mac Studio M5 Ultra (see `power/` results).

## Bottom line

In 2026 power smoothing stopped being a courtesy and became a grid rule. NERC adopted standards for computational loads in October and sent them to FERC, and ERCOT has floated a hard number: no more than 10 MW peak to peak in any 5 seconds. Fake load is the fastest fix and the most wasteful; storage is the only one that doesn't burn energy, so the industry is moving toward capacitors in the rack and batteries at the site, with filler kept for ramps and edge cases.

At home scale the analogy mostly breaks on *size* but holds on *shape*: a few hundred watts cannot overload a 15 A circuit, yet a home GFCI breaker (shared with three other circuits) tripped repeatedly when the Mac's load stepped up suddenly. A soft start (ramp, floor, wind-down) is the desk-scale version of the hyperscalers' ramp-rate fix.

## Why training swings power

Synchronous training alternates compute phases (near TDP) and communication or checkpoint phases (near idle) across thousands of GPUs at once. Meta's Llama 3 paper (2024) reports datacenter power swinging by "tens of megawatts, stretching the limits of the power grid". The danger is not only size but frequency: swings in roughly the 0.1–20 Hz band can excite turbine-shaft and long-line resonances and damage grid equipment (Choukse et al., 2025).

## What grid operators now require

- **NERC Level 3 alert, May 4, 2026.** NERC's highest alert level, after data centers dropped load or oscillated demand. Seven essential actions: collect min/max MW and IT vs. cooling share, commissioning tests at full and no load, dynamic fault recorders. Followed 2025 Eastern Interconnection events of about 1,800 MW and 1,300 MW dropping at once. (Utility Dive, May 5, 2026)
- **NERC Project 2026-02 standards, adopted by NERC's board Oct 26, 2026.** Modeling, operating data, communications, protection coordination and disturbance monitoring for computational loads ≥ 50 MW at ≥ 100 kV. FERC approval is the remaining step. (Utility Dive, Oct 27, 2026)
- **ERCOT.** Ride-through rules for loads ≥ 75 MW took effect Aug 1, 2026. A power-variation limit is still in discussion; the June 19, 2026 draft reads: *active power variation, filtered to keep 0.1–55 Hz, shall not exceed 10 MW peak to peak over any rolling 5-second window.* No final text found as of 2026-11-29.
- **How utilities frame it** (Microsoft, Oct 2025): ramp rate (MW/s up and down), dynamic range, and oscillation magnitude in critical bands (~0.1–20 Hz).

## Who does what

| Operator | Method | Reported result | Date |
|---|---|---|---|
| Microsoft / OpenAI / NVIDIA | "Firefly": watch GPU activity at ~1 ms, inject scaled matmuls via NVIDIA MPS when the real job dips | Power held near 100% TDP, under 5% slowdown | Aug 2025 |
| NVIDIA GB200 | Firmware ramp-up/down rate (W/s), minimum power floor (up to 90% TDP), stop delay | 90% floor ≈ 10.5% extra energy (simulation) | 2025 |
| NVIDIA GB300 NVL72 | Power-cap ramp at start, capacitors in power shelves, "GPU burner" at the end | 65 J/GPU; peak grid demand −30% (NVIDIA) | Jul 2025 |
| NVIDIA Vera Rubin NVL72 | "Intelligent Power Smoothing", closed-loop capacitor monitoring | 400 J/GPU (NVIDIA claim) | 2026 |
| Google (TPU) | Compiler rebalances work around sync points so utilization stays flat (shapes the real job, no fake load) | Swing ~50% smaller, &lt;1% slowdown | Feb 2025 |
| Oracle (OCI) | Cooperating filler runs small GEMMs in gaps; a tiny probe kernel detects idle in ms (NVML too slow) | Fills valleys without significant slowdown | Mar 2026 |
| xAI Colossus | Tesla Megapack batteries buffer the site | Reported by SemiAnalysis | 2025 |
| Site storage vendors | Supercapacitors (Siemens Energy E-statcom, Eaton XLHV), NVIDIA BESS guidelines | Supercaps for sub-second, batteries for longer | 2026 |

Reported, not verified: SemiAnalysis (2025) says engineers added a flag named `pytorch_no_powerplant_blowup=1` to generate dummy loads.

## What each approach costs

- **Fake load** (filler, burner, floor): fastest, no new hardware; burns energy on purpose, can slow the real job, needs per-workload tuning. Hardware floors may still miss the strictest limits.
- **Shaping the real job** (Google): cheapest in energy; needs control of compiler and chip.
- **Storage**: the only approach that saves energy and lets a site provision near average instead of peak; costs capital, space and component wear.
- **Recommended combination** (Microsoft/OpenAI/NVIDIA): storage for steady-state swings, GPU-level smoothing for start, stop and corner cases.

## Newest: smoothing as a security control

Bit2Watt (Zhejiang University, CHES 2026) shows a cloud tenant could deliberately toggle GPUs between heavy and idle to inject power swings (lab-tested on A100/V100 at 1.5–6 kHz; a real attack needs many synchronized GPUs). Defenses: batteries, supercaps, harmonic filters, anomaly detection on GPU utilization.

## Home case study: one Mac Studio behind a shared GFCI

- **Symptom:** a home GFCI breaker, protecting the rack's circuit plus three others, tripped six times on 2026-11-28. One trip came within seconds of switching the Mac out of macOS Low Power Mode while a job was loading (a step from ~15 W to ~100–180 W). Average draw was far below a 15 A circuit's 1,800 W (1,440 W continuous), so this is not overcurrent.
- **Likely mechanism:** a GFCI trips when line and neutral currents differ by about 4–6 mA, meaning current is leaking to ground. Every switching power supply has EMI-filter Y-capacitors from line to ground that leak a little current by design, and the leakage of every device behind one GFCI adds up. With a server rack plus three other circuits on one GFCI, the standing leakage can sit near the threshold, and the transient during a sudden load step (inrush, filter charging, high-frequency noise) pushes it over. Ramping slowly keeps those transients small. A real ground fault or a shared neutral would also trip it, so trips with no load step would point at the wiring instead.
- **Real fix:** the other circuits behind this GFCI carry little (a TV and some lights), so most of the leakage is the homelab's own power supplies. Options, for an electrician: test the GFCI's actual trip threshold and replace it if it has become oversensitive with age, measure standing leakage with a leakage clamp meter, and if the lab alone sits near 5 mA, feed it from a circuit without GFCI where code allows.
- **Mitigation (desk-scale smoothing):** keep Low Power Mode on and never toggle it during jobs; wait 30 min after boot; a keep-warm matmul job ramps a steady background load 0 → 50% duty linearly over 4 minutes and holds it as a floor so trial gaps don't drop to idle; jobs start only from that warm baseline; a 2-minute ramp-down at the end. Script: `bench/keepwarm.py`.
- **UPS note:** a line-interactive UPS passes load current through on utility power, so the breaker still sees each step and the downstream leakage. An online (double-conversion) UPS presents a steadier rectifier load, but its own filters also leak to ground. (Reasoning, not measured.)
- **Data:** per-second power logs and the analysis of whether trips line up with steps up, steps down, or neither are in `power/results/`.

## Sources

- Utility Dive: NERC Level 3 alert (May 5, 2026) https://www.utilitydive.com/news/nerc-issues-rare-level-3-alert-over-data-center-load-losses/819295/
- Utility Dive: NERC computational-load standards adopted (Oct 27, 2026) https://www.utilitydive.com/news/reliability-standards-ai-data-centers-crypto-miners-pass-final-nerc-ba/833094/
- ERCOT: LCL power variation limit discussion (Jun 19, 2026) https://www.ercot.com/files/docs/2026/06/19/ERCOT-LCL-Power-Variation-Limit-Discussion_fin.pdf
- ERCOT: interconnection and grid analysis update (Sep 2026) https://www.ercot.com/files/docs/2026/09/17/10-Interconnection-and-Grid-Analysis-Update-REVISED.pdf
- Microsoft: Power stabilization for AI training datacenters (Oct 13, 2025) https://techcommunity.microsoft.com/blog/azurecompute/power-stabilization-for-ai-training-datacenters/4460937
- Choukse et al., arXiv 2508.14318 (Aug 2025) https://arxiv.org/abs/2508.14318
- Meta, The Llama 3 Herd of Models (2024) https://arxiv.org/abs/2407.21783
- Google Cloud: Mitigating power and thermal fluctuations (Feb 11, 2025) https://cloud.google.com/blog/topics/systems/mitigating-power-and-thermal-fluctuations-in-ml-infrastructure
- Oracle: GPU power smoothing for large-scale training (Mar 9, 2026) https://blogs.oracle.com/cloud-infrastructure/behind-the-scenes-gpu-power-smoothing-ai-training
- NVIDIA: GB300 NVL72 steady power (Jul 28, 2025) https://developer.nvidia.com/blog/how-new-gb300-nvl72-features-provide-steady-power-for-ai
- NVIDIA: BESS for AI factories (Jun 10, 2026) https://developer.nvidia.com/blog/designing-production-ready-battery-energy-storage-systems-for-ai-factories/
- NVIDIA: Gigawatt AI factories, Vera Rubin https://blogs.nvidia.com/blog/gigawatt-ai-factories-ocp-vera-rubin
- SemiAnalysis: AI training load fluctuations at gigawatt scale https://newsletter.semianalysis.com/p/ai-training-load-fluctuations-at-gigawatt-scale-risk-of-power-grid-blackout
- IEEE Spectrum: supercapacitors for data centers https://spectrum.ieee.org/supercapacitor-2671883490
- Bit2Watt, arXiv 2607.05993 (Jul 2026) https://arxiv.org/abs/2607.05993 ; CSA research note https://labs.cloudsecurityalliance.org/research/csa-research-note-bit2watt-ai-datacenter-grid-risk-20260801/
