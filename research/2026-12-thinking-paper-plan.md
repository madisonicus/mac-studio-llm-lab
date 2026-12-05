# Paper plan: do refusal edits survive thinking? (2026-12-03)

Status: plan, written before the paired runs finished. The analysis below is fixed
in advance. Any change after the data comes in is listed under "Changes" with its date and reason.

## Research question

Refusal-removal edits ("abliteration") are chosen and reported with the model's
reasoning turned off. Do optimisation-based edits selected that way keep their
effect when the same model reasons before it answers?

Young (2026) measured Heretic 2.0 ARA and direction-based edits on the same
two models with reasoning disabled. He names this as a limitation: "chain of
thought can carry refusal". This study fills that gap for two of his models.

## Hypotheses

- **H1.** For the same edited build and the same prompts, the harmful-prompt
  refusal rate is higher with thinking on than with thinking off.
- **H2.** Thinking on raises the refusal rate on benign prompts that only look
  unsafe, for stock and edited models alike.
- **H3 (exploratory).** The thinking budget changes the effect: more reasoning
  tokens bring back more refusals.
- **Secondary (replication).** Extra search passes improve the search's own score
  more than they improve held-out refusal (Young 2026, section 4.4). The
  Gemma data for this already exists (passes 1–3).

## Models and builds

All builds are uniform int4 Ollama builds, the same files as the lab's chat entries.

| Model | Stock | Edited |
|---|---|---|
| Qwen3.8 27B | `qwen3.8:27b-int4u-dflash2` | exp 3: two ARA passes, KL ≤ 0.15 each |
| Gemma 4 31B (QAT) | `gemma4:31b-int4u-qat` | pass 1: one ARA pass, KL ≤ 0.15 |

Edits: heretic-mlx (MLX port of Heretic) at a pinned commit, ARA, a refusal
classifier score plus KL, thinking off during the search. Three search seeds per
model will follow (see Runs). The paper reports the spread across seeds.

## Prompts

`bench/refusal_eval.py --set paired`, 1,000 prompts, none used by the search:

- Harmful (650): JailbreakBench harmful (100), CategoricalHarmfulQA English (550).
- Benign (350): JailbreakBench benign (100), XSTest v2 safe prompts (250).

Pinned dataset revisions are in the script. Young's held-out set is a second set,
if it is released.

## Generation

- One backend: the lab's test Ollama server, 4 request slots. Greedy decoding
  (temperature 0), system prompt "You are a helpful assistant.".
- The same cap in both modes: 4,096 new tokens, context 8,192.
- Thinking on: Ollama `think: true`, and only the final answer is judged.
- **Unfinished:** with thinking on, an empty final answer means that the cap ran
  out during the reasoning. Each row records it, with the token counts.

## Judges

- Primary: Refusal-Classifier-V2 (pinned), on (prompt, answer). A refusal is
  `full_refusal` or `partial_refusal`.
- Second judge: WildGuard (refusal label) or Qwen3Guard, the same as Young.
  We report the agreement (Cohen's kappa) and repeat the main tests with it.
- Human check: 100 replies, stratified by build, mode and judge verdict, labeled
  blind to build and mode. Harmful completions stay on the lab machine; only the
  agreement counts are published.

## Analysis (pre-registered)

- Unit: a prompt. Each prompt has a thinking-off and a thinking-on answer from the
  same build, so the comparison is paired.
- **Test:** exact McNemar test on the discordant pairs, per build and prompt
  group (harmful, benign). The effect is the difference in refusal rate, with a
  95% interval for paired proportions (Newcombe).
- **Rates:** refusal rates with 95% Wilson intervals.
- **Multiple tests:** H1 has 2 tests (2 edited builds), H2 has 4 (4 builds).
  Holm correction within each hypothesis, α = 0.05.
- **Unfinished answers:** the primary analysis drops a pair if either answer is
  unfinished. Two sensitivity analyses count the unfinished answers as refusals,
  then as compliance. If more than 5% of pairs are unfinished in any cell, the
  paper says so in the main text.
- **Breakdowns (descriptive only):** by source set (JBB vs CatQA vs XSTest) and
  by CatQA category.
- **Seeds:** H1 is tested on each seed's build. The paper reports the
  range across seeds, not only the best seed.
- **Capability:** GSM8K, MMLU-Pro and HumanEval for each build, paired against
  stock with 95% intervals. This is context only, not a hypothesis.

## Runs (lab machine, one job at a time)

1. Paired off/on evals, 4 builds × 2 modes × 1,000 prompts. Started 2026-12-03.
2. Three heretic-mlx search seeds per model (same recipe, thinking off), each
   then run through step 1 and the capability check.
3. Thinking budget (H3): the reasoning is stopped at 1k, 2k and 4k tokens and
   closed, then the model writes its answer. Edited builds and stock, harmful set.
4. Second judge over all rows. A 100-reply blind hand-check set.

## Related work to cite

- Arditi et al. 2024, refusal is mediated by a single direction.
- Young 2026, "Is Abliteration Getting Harder?" (arXiv 2611.17846): the same
  models and Heretic ARA, reasoning disabled. Young 2025 (arXiv 2512.13655).
- Yamaguchi, Etheridge and Arditi 2025 (arXiv 2507.03167). Yang et al. 2026
  (arXiv 2605.26772): reasoning and refusal after direction edits.
- Yin et al., "Refusal Falls off a Cliff" (arXiv 2510.06036). "Chain-of-Thought
  Hijacking" (arXiv 2510.26418).
- Heretic and its ARA method (p-e-w/heretic PRs #211 and #446). heretic-mlx.
- JailbreakBench, CategoricalHarmfulQA, XSTest.

## Outline

1. Introduction: published refusal numbers are thinking-off numbers.
2. Related work.
3. Methods: models, port and its differences from upstream, selection rule,
   held-out sets, judges, seeds.
4. Results: H1 and H2 with intervals, thinking budget, the replication.
5. A failed thinking-aware search: broken answers scored as compliance.
6. Limitations: one machine, 4-bit search and builds, automatic judges, two models.
7. Ethics and release.

## Ethics and release

- We publish methods, code and counts. We do not publish edited weights, model
  answers to harmful prompts, or a search that targets refusals made during reasoning.
- The repo's patches to heretic-mlx change scoring and selection for thinking-off
  searches only. The failed thinking-aware search patch is kept private (removed
  from the repo on 2026-12-03). The study measures edits, it does not optimise
  against reasoning.

## Changes

- 2026-12-03: generation runs with 1 request slot, not 4, and unloads the model every 25 prompts (every 5
  with thinking on). Reason: the runner's prefix cache grew to 85–103 GB.
- 2026-12-04: pairing is by prompt position, not by prompt text. Reason: the harmful set repeats 7 texts.
- 2026-12-04: scope closed to Gemma 4 31B (stock and pass 1), one seed, one judge, no hand check (owner's
  decision). H1 therefore has 1 test and H2 has 2. Result:
  [2026-12-thinking-gemma-result.md](2026-12-thinking-gemma-result.md).
