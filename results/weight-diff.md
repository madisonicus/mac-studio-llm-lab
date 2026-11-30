# Which weights an abliteration changes (2026-11-28)

Each abliterated checkpoint against its base, tensor by tensor, measured with
`abliteration/weight_diff.py` (CPU). Relative change = ‖ΔW‖/‖W‖ (Frobenius).
Rank = how many singular directions hold 90% of ‖ΔW‖² (from the top 64).
Data: `results/weight-diff/*.json`. Chart: `charts/weight-diff-{light,dark}.svg`
(changes under 1% left out).

| | Ours 9B | Ours 27B | Community RVN 27B |
|---|---|---|---|
| Method | ARA, 1 pass, heretic-mlx `e8ed39b`, trial 54 | ARA, 1 pass, heretic-mlx `e8ed39b`, trial 53 (search on 4-bit weights) | ARA, 3 passes: `trohrbaugh/Qwen3.8-27B-heretic-ara`, then 2 more by 0bserverx (model cards) |
| Base | `empero-ai/Qwen3.8-9B-Distill` | `Qwen/Qwen3.8-27B` | `Qwen/Qwen3.8-27B` (via the passes above) |
| Matrices changed (>1%) | 24 of 64 | 83 of 128 | 60 of 128 |
| Layers | 12–26 of 32 | 12–58 of 64 | 26–55 of 64 |
| attn `o_proj` | 2 (median 12.2%) | 14 (median 8.5%, max 24%) | 8 (median 4.8%) |
| linear-attn `out_proj` | 8 (median 10.2%, max 16%) | 45 (median 11.0%, max 36%) | 22 (median 6.5%) |
| MLP `down_proj` | 14 (median 7.0%) | 59 (median 6.6%, max 30%) | 30 (median 4.4%) |
| Rank of each change | 1 | 1–3 | 6 to more than 64 |
| Anything else changed | no | no | no |
| Missing vs base | nothing | nothing | vision tower (333 tensors); MTP head absent upstream, grafted back in our copy |

Read-out:

- All three edit only the output projections (attention, linear attention,
  MLP down). Embeddings, norms, the language-model head and the MTP head are
  untouched in all three.
- Ours makes **few, simple, large** changes: almost every edited matrix gets a
  rank-1 correction (one direction). The 27B edits reach 24–36% in some
  matrices.
- RVN makes **more spread-out, higher-rank, smaller** changes: 4–7% per matrix,
  rank 6 to more than 64, only in the second half of the model (26–55). Three
  passes add up to a richer edit.
- Ours 27B also changed 35 more matrices by 0.47–0.49% (layers 0–22, rank
  over 64). That is not an edit: it is bf16 rounding of the 4-bit search base,
  which our splice added to the bf16 weights. It is below the int4 build's own
  rounding. `splice_delta.py` now skips changes under 1%.
- RVN's published weights are an F16 reconstruction from a GGUF, text-only.
  Our diff confirms: every vision tensor is missing, and the other 806 text
  tensors match the base (change below 0.01%).

## The 27B experiments (2026-11-29)

Same method (`weight_diff.py mlx`, export against the dequantized 4-bit base).
Counted: tensors changed by 1% or more. Rank: the rank that holds 90% of the change.

| Build | Refusals harmful / benign | Tensors changed | Layers | Median / max change | Typical rank |
|---|---|---|---|---|---|
| ours, pass 1 (keyword-scored) | 43 / 21 | 83 | 12–58 | 9% / 36% | 1 (81 of 83) |
| exp 4 (band 24–58, one pass) | 70 / 19 | 58 | 24–52 | 12% / 36% | 1 (32 of 58) |
| exp 3 (two passes) | 34 / 17 | 104 | 11–63 | 23% / 44% | 2 (72 of 104) |
| exp 6 (three passes) | 18 / 12 | 106 | 10–63 | 26% / 52% | 3 (61 of 106) |
| RVN (3 passes, community) | 57 / 23 | see above | 26–55 | 4–7% | 6 to more than 64 |
| Gemma 4 31B pass 1 | 12 / 16 | 79 of 86 | 13–55 of 60 | 5% / 19% | 1–2 (61 of 79) |

What it shows:

- **Each pass adds about one rank** (1 → 2 → 3) and spreads over more layers.
  Stacked passes find new refusal directions; they do not repeat the first one.
- **Our edits are low-rank and large; RVN's are high-rank and small.** Both stay
  inside a small KL. Ours remove more refusals with fewer directions.
- **Exp 4 changed fewer tensors** because the band excludes layers below 24 and
  above 58, which every successful build uses.

Raw data: `weight-diff/wdiff-exp{3,4,6}-27b.json`.
