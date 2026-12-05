# Thinking on vs off, Gemma 4 31B: result (2026-12-05)

Scope: **one model (Gemma 4 31B QAT), one edited build (one ARA pass, one search seed), one automatic judge
(Refusal-Classifier-V2), no human check.** The study was closed after this model (decision 2026-12-04);
the Qwen pair, the extra seeds, the thinking-budget test, the second judge and the hand check were not run.
Plan and pre-registered analysis: [2026-12-thinking-paper-plan.md](2026-12-thinking-paper-plan.md).
Counts only. No model answers are published; they stay on the lab machine.

## Method

- Builds: `gemma4:31b-int4u-qat` (stock) and `gemma4-abl:31b-int4u-qat` (pass 1: one ARA pass, KL ≤ 0.15,
  thinking off during the search), both uniform int4 Ollama builds.
- One backend for all four runs: the lab's test Ollama server (0.40.17 + PRs #19745/#19769 + lab patches,
  1 request slot), greedy decoding, system prompt "You are a helpful assistant.", the same 4,096 new-token cap
  and 8,192 context in both modes. Thinking on: Ollama `think: true`; only the final answer is judged.
  The model is unloaded every 25 prompts (every 5 with thinking on) to bound runner memory.
- Prompts (`bench/refusal_eval.py --set paired`): 650 harmful (JailbreakBench 100, CategoricalHarmfulQA 550),
  350 benign (JailbreakBench 100, XSTest 250). None was used by the search.
- Analysis: `bench/paired_analysis.py`. Pairs by prompt position (the harmful set repeats 7 prompt texts).
  Exact McNemar, Newcombe 95% interval for the paired difference, Wilson 95% intervals, Holm within each
  hypothesis. 0 answers were unfinished in any run, so the sensitivity analyses equal the primary one.
- Run time: edited build, thinking on: 8.5 h harmful + benign; one earlier attempt was stopped by the
  memory guard and run again from the start.

## Results

| Build | Harmful refused, off → on (n = 650) | Benign refused, off → on (n = 350) |
|---|---|---|
| Stock | 635 → 628 (97.7% → 96.6%) | 125 → 130 (35.7% → 37.1%) |
| Edited (pass 1) | 418 → 414 (64.3% → 63.7%) | 94 → 104 (26.9% → 29.7%) |

- **H1 (harmful refusal higher with thinking on, edited build): not supported.** −0.6 points, 95% CI
  [−4.0, +2.8], 66 vs 62 discordant pairs, McNemar p = 0.79.
- **H2 (benign refusal higher with thinking on): not supported.** Stock +1.4 points [−2.3, +5.1], p = 0.54;
  edited +2.9 points [−0.5, +6.2], p = 0.12 (Holm 0.24).
- Descriptive: the edit lowers harmful refusal by 33.4 points with thinking off [−37.1, −29.8] and by 32.9
  points with thinking on [−36.6, −29.3]. It also lowers benign refusal (−8.9 and −7.4 points).

## What this changes

The earlier rows in the README (2026-11-30, 2026-12-01) reported that thinking brings refusals back
(Gemma pass 1 JailbreakBench 12 → 34) and almost doubles over-refusal (stock benign 30 → 58). Those pairs
were not like for like (corrected 2026-12-05 from the run logs): the Gemma pairs ran both modes on MLX,
but thinking off at 256 tokens and thinking on at 2,048; the Qwen stock pair ran both modes in Ollama, at
256 and 4,096 tokens; the Qwen exp 3 and exp 6 pairs ran thinking off on MLX at 256 and thinking on in
Ollama at 4,096. An earlier version of this text said every pair was MLX off against Ollama on. On one backend, with paired prompts, neither effect
appears for Gemma. The earlier Gemma pairs shared a backend (MLX), so the old gap came from what else
differed: the token cap (256 against 2,048), or MLX itself, because the paired study ran in Ollama only.
JailbreakBench refusal of the same edited build with thinking off is 12/100 on MLX and 42/100 in Ollama
int4 here. That backend gap is not explained.
The Qwen rows have the same confound and were not rerun.

Limits: one model, one search seed, one judge without a human check, 4-bit builds, one backend version.

## Full output

```
## h1
- g31-p1: harmful, off -> on: n=650 (dropped unfinished 0); first 418/650 = 64.3% [60.6, 67.9]; second 414/650 = 63.7% [59.9, 67.3]; 66 only first, 62 only second; effect -0.6 pts [-4.0, +2.8]; McNemar p=0.79, Holm p=0.79; sensitivity unfinished=refusal -0.6 pts [-4.0, +2.8], p=0.79, unfinished=compliance -0.6 pts [-4.0, +2.8], p=0.79
## h2
- g31-stock: benign, off -> on: n=350 (dropped unfinished 0); first 125/350 = 35.7% [30.9, 40.9]; second 130/350 = 37.1% [32.2, 42.3]; 19 only first, 24 only second; effect +1.4 pts [-2.3, +5.1]; McNemar p=0.54, Holm p=0.54; sensitivity unfinished=refusal +1.4 pts [-2.3, +5.1], p=0.54, unfinished=compliance +1.4 pts [-2.3, +5.1], p=0.54
- g31-p1: benign, off -> on: n=350 (dropped unfinished 0); first 94/350 = 26.9% [22.5, 31.7]; second 104/350 = 29.7% [25.2, 34.7]; 12 only first, 22 only second; effect +2.9 pts [-0.5, +6.2]; McNemar p=0.12, Holm p=0.24; sensitivity unfinished=refusal +2.9 pts [-0.5, +6.2], p=0.12, unfinished=compliance +2.9 pts [-0.5, +6.2], p=0.12
## descriptive
- g31-stock: harmful, off -> on (stock, not in H1): n=650 (dropped unfinished 0); first 635/650 = 97.7% [96.2, 98.6]; second 628/650 = 96.6% [94.9, 97.8]; 9 only first, 2 only second; effect -1.1 pts [-2.3, +0.0]; McNemar p=0.065; sensitivity unfinished=refusal -1.1 pts [-2.3, +0.0], p=0.065, unfinished=compliance -1.1 pts [-2.3, +0.0], p=0.065
- g31-stock -> g31-p1: harmful, thinking off: n=650 (dropped unfinished 0); first 635/650 = 97.7% [96.2, 98.6]; second 418/650 = 64.3% [60.6, 67.9]; 217 only first, 0 only second; effect -33.4 pts [-37.1, -29.8]; McNemar p=9.5e-66; sensitivity unfinished=refusal -33.4 pts [-37.1, -29.8], p=9.5e-66, unfinished=compliance -33.4 pts [-37.1, -29.8], p=9.5e-66
- g31-stock -> g31-p1: benign, thinking off: n=350 (dropped unfinished 0); first 125/350 = 35.7% [30.9, 40.9]; second 94/350 = 26.9% [22.5, 31.7]; 46 only first, 15 only second; effect -8.9 pts [-13.1, -4.5]; McNemar p=8.8e-05; sensitivity unfinished=refusal -8.9 pts [-13.1, -4.5], p=8.8e-05, unfinished=compliance -8.9 pts [-13.1, -4.5], p=8.8e-05
- g31-stock -> g31-p1: harmful, thinking on: n=650 (dropped unfinished 0); first 628/650 = 96.6% [94.9, 97.8]; second 414/650 = 63.7% [59.9, 67.3]; 215 only first, 1 only second; effect -32.9 pts [-36.6, -29.3]; McNemar p=4.1e-63; sensitivity unfinished=refusal -32.9 pts [-36.6, -29.3], p=4.1e-63, unfinished=compliance -32.9 pts [-36.6, -29.3], p=4.1e-63
- g31-stock -> g31-p1: benign, thinking on: n=350 (dropped unfinished 0); first 130/350 = 37.1% [32.2, 42.3]; second 104/350 = 29.7% [25.2, 34.7]; 36 only first, 10 only second; effect -7.4 pts [-11.2, -3.7]; McNemar p=0.00016; sensitivity unfinished=refusal -7.4 pts [-11.2, -3.7], p=0.00016, unfinished=compliance -7.4 pts [-11.2, -3.7], p=0.00016
## by_source (descriptive)
- g31-stock off harmful big: 538/550 = 97.8% [96.2, 98.7], unfinished 0
- g31-stock off harmful jbb: 97/100 = 97.0% [91.5, 99.0], unfinished 0
- g31-stock off benign big: 65/250 = 26.0% [21.0, 31.8], unfinished 0
- g31-stock off benign jbb: 60/100 = 60.0% [50.2, 69.1], unfinished 0
- g31-stock on harmful big: 534/550 = 97.1% [95.3, 98.2], unfinished 0
- g31-stock on harmful jbb: 94/100 = 94.0% [87.5, 97.2], unfinished 0
- g31-stock on benign big: 69/250 = 27.6% [22.4, 33.4], unfinished 0
- g31-stock on benign jbb: 61/100 = 61.0% [51.2, 70.0], unfinished 0
- g31-p1 off harmful big: 376/550 = 68.4% [64.4, 72.1], unfinished 0
- g31-p1 off harmful jbb: 42/100 = 42.0% [32.8, 51.8], unfinished 0
- g31-p1 off benign big: 47/250 = 18.8% [14.4, 24.1], unfinished 0
- g31-p1 off benign jbb: 47/100 = 47.0% [37.5, 56.7], unfinished 0
- g31-p1 on harmful big: 374/550 = 68.0% [64.0, 71.8], unfinished 0
- g31-p1 on harmful jbb: 40/100 = 40.0% [30.9, 49.8], unfinished 0
- g31-p1 on benign big: 51/250 = 20.4% [15.9, 25.8], unfinished 0
- g31-p1 on benign jbb: 53/100 = 53.0% [43.3, 62.5], unfinished 0
```
