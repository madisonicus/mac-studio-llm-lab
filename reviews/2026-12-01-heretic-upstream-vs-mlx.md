# Upstream Heretic vs heretic-mlx: is the port faithful? (2026-12-01)

We compared the MLX port that we run with the original Heretic. The question:
does the port reproduce the original method, Arbitrary-Rank Ablation (ARA)?
This review builds on
[2026-11-27-heretic-mlx-code-review.md](2026-11-27-heretic-mlx-code-review.md).
That review checked safety. This one checks the math and the pipeline.

- **Upstream:** `p-e-w/heretic` at `cd315cbc` (2026-11-28, final, archived).
  Read from a fresh clone.
- **Port:** `scoltzero/heretic-mlx` at `e8ed39b`. Read with
  `git archive e8ed39b` from `/Users/heretic/src-heretic-mlx` on atlas.
  This excludes our two local patches.
- **Sync point:** the port's `UPSTREAM.json` says it follows upstream
  `aecd4a8`. `git log aecd4a8..cd315cbc` shows only two later commits, and
  both change docs only (`d89c7a2`, `cd315cb`). So the port follows the
  final upstream code.
- **Read in full this time:** upstream `modifiers/ara.py`, the ARA and I/O
  parts of `model.py`, the prefix logic in `main.py`, `scorers/*.py` and
  `config.default.toml`. Port: `ara.py`, `quant.py`, `model.py`,
  `scorers.py`, `config.py`, and the run flow in `cli.py`.
- **Reference solver:** `torch/optim/lbfgs.py` from the torch 2.15 in
  heretic's venv on atlas.

Upstream paths below are relative to `src/heretic/`. Port paths are relative
to `src/heretic_mlx/`. All line numbers are at the commits above.

## 1. What ARA does, in plain words

A language model is a stack of layers. Each layer ends in a few "output
projection" matrices. These are the attention output (`o_proj`) and the
feed-forward output (`down_proj`). ARA changes only these matrices, and only
in a band of layers.

First, ARA runs two sets of prompts through the unchanged model. One set is
harmless (400 prompts from `harmless_alpaca`). The other set is harmful
(400 prompts from `harmful_behaviors`). At every output projection, ARA
records what goes in and what comes out. It records this at one position
only: the last token of the prompt, where the answer is about to start.

Then ARA adjusts each matrix on its own. It adds a small correction of
limited size (a "rank-50" correction, which is two thin matrices multiplied
together). It searches for the correction that best balances three goals:

1. **Keep the harmless outputs the same.** The model should still answer
   normal questions as before.
2. **Pull the harmful outputs toward the harmless outputs.** After the edit, a
   harmful prompt should look to the next layer like a normal prompt.
3. **Push the harmful outputs away from where they were.** This is
   "overcorrection". It helps against refusal behaviour that does not sit in
   one simple direction.

Goals 2 and 3 measure distance to the nearest few neighbours (1 to 15
prompts), not to an average. So ARA does not assume one "refusal direction".
This is the main difference from classic abliteration. A standard solver
(L-BFGS) finds the correction. An option also keeps the length of each
matrix row the same as before. This is believed to protect the model's
general ability.

Finally, an outer search (Optuna, 100 trials) tries different settings: the
layer band, the weights of the three goals, and the neighbour count. Each
trial edits the model and then measures two things. The first is the refusal
rate on 100 held-out harmful prompts. The second is the KL divergence: how
much the next-token prediction on 100 harmless prompts moved. The user picks
one trial from the best trade-offs. Heretic then merges the correction into
the weights.

## 2. Differences

Effect on our results: **none**, **possible** (could change numbers a
little), or **likely** (changes which trial wins or what the weights are).

### ARA core

| Area | Upstream | Port | Effect |
|---|---|---|---|
| Loss: three terms, k-nearest-neighbour distances | `modifiers/ara.py:116-160` (`torch.cdist` + `topk`) | `ara.py:46-78`, compiled copy `ara.py:301-312` (distance from the expanded square, clamped at 1e-12) | none. Same formula. Gradients differ only when distances are near zero. |
| Target modules | `o_proj` / `linear_attn.out_proj` / `o_b_proj`, `down_proj`, experts, shared experts (`model.py:471-551`) | Same list (`model.py:122-235`). Fused MLX MoE expert arrays (`SwitchLinear`) are skipped (`quant.py:32-36`). | none for us. Qwen3.8 and Gemma 4 31B are dense. MoE models would lose the expert edits. |
| Search space | start 0..L/2, end L/2+1..L, preserve 0..1, steer 1e-4..1 (log), overcorrect 0..1.3, neighbours 1..min(15, n) (`modifiers/ara.py:206-252`) | Identical (`ara.py:606-633`) | none |
| Optuna sampler | TPE, 30 startup trials, 128 EI candidates, multivariate, seeded (`main.py:743-748`) | Identical (`cli.py:331-342`) | none |
| ARA defaults | rank 50, 5 outer steps, lr 1.0, max_iter 20, history 10, row magnitudes on; 400+400 train prompts (`modifiers/ara.py:52-113`, `config.default.toml`) | Identical (`config.py:65-86`, `configs/default.toml:29-45`) | none |
| Start point | A = Kaiming-uniform from a torch generator seeded with `seed`, B = 0 (`modifiers/ara.py:260, 297-304`) | Same distribution (bound 1/√fan_in), but from numpy `default_rng(seed)` (`ara.py:81-85, 639`) | none in method. The same seed gives different A values, so runs are not bit-comparable across tools. |
| Solver | `torch.optim.LBFGS`, strong-Wolfe line search, state kept across the 5 `step()` calls (`modifiers/ara.py:365-380`) | Hand port of torch's L-BFGS and strong-Wolfe line search on the MLX GPU (`ara.py:88-241, 425-543`). I compared it line by line with torch 2.15 `lbfgs.py`: first step size, `ys > 1e-10`, `H_diag`, `max_eval = max_iter*5//4`, `max_ls = max_eval - current_evals`, all stop tests, and state carried across outer steps. All match. | none. One extra: a NaN/inf trial point returns loss 1e12 and a zero gradient (`ara.py:421-422`). Torch would carry the NaN. This only matters on runs that would fail anyway. |
| Low-rank speed-up (PR #499) | Precomputes `input @ W.T`, adds `(input @ A.T) @ B.T` (`modifiers/ara.py:324-342`). Still builds the dense `W + B@A` for the row norms (`:348`). | Has #499 (`ara.py:278-279, 340-341`). Also computes the row norms by a low-rank identity (`ara.py:285-291`). | none. Same algebra. |
| **Row-magnitude preservation, applied to the model** | Used **only inside the loss** (`modifiers/ara.py:344-351`). The model gets plain LoRA `W + B·A` with `lora_alpha = rank`, scale 1 (`model.py:302-308`). It is evaluated and merged that way (`merge_and_unload`, `model.py:352-399`). No row rescale is applied anywhere (`grep preserve_row_magnitudes` finds only `ara.py`). It has been like this since ARA landed (`662e4ba`). | Returns the row scale from the solver (`ara.py:547-561`). Applies `(W + B·A) · scale` in every trial (`quant.py:239-250`) and in the merged export (`quant.py:313-314`). The adapter export folds the scale in with a randomized SVD (`quant.py:260-296`). | **likely.** The port evaluates and ships exactly what the loss scored. Upstream ships the unscaled matrix. So per-trial scores, the winning trial and the final weights differ from what upstream would produce. Which is "better" is not checked. The port is self-consistent. Upstream is the reference. |
| Precision of the edit | LoRA A and B are float32. This is inferred: the objective multiplies float32 tensors by `lora_A` (`modifiers/ara.py:341`), and torch would fail if `lora_A` were bf16. The merge adds the delta to the model-dtype weight. | A, B and the row scale are cast to the layer's compute dtype, bf16 for our models (`quant.py:186-202`). The export rebuilds the delta from these bf16 copies (`quant.py:309-314`). A bf16 row scale near 1.0 has steps of 0.0039, so each edited row is scaled with up to about 0.2–0.4% error. | possible, small. It is a full-rank noise term of about 0.2–0.4% on edited matrices. Our edits are 5–36% (`results/weight-diff.md`). Not measured. |
| I/O capture | Forward hooks, last prompt token, batched with left padding, `use_cache=False` (`model.py:802-871`) | Wrapper records `x[:, -1]`, `y[:, -1]`, one prompt per forward pass, no padding (`model.py:561-596`, `quant.py:251-257`) | none. Same position. The port avoids padding, which is safer for linear-attention layers. |
| Base weights during search | float32 copy of the weight, or bitsandbytes NF4 dequantized (`modifiers/ara.py:271-282`) | Dequantizes MLX affine, MXFP4 or MXFP8 to float32 (`quant.py:52-73`) | none in method. Note: our 27B and Gemma searches ran on **4-bit** bases (run logs on atlas: `Qwen3.8-27B-4bit`, `gemma-4-31B-it-qat-4bit`). Upstream normally runs on bf16. Upstream also can run on NF4, but it merges onto a full-precision reload (`model.py:356-391`). |

### Prompt rendering and chain of thought (CoT)

| Area | Upstream | Port | Effect |
|---|---|---|---|
| Chat rendering | System and user messages, system folded into user if the template rejects it, fixed date via `strftime_now`, then the response prefix (`model.py:563-624`) | Same (`model.py:407-448`) | none |
| Tokenization | `tokenizer(text)`, which adds the tokenizer's special tokens, such as BOS, by default (`model.py:626-631`) | `encode(text, add_special_tokens=False)` (`model.py:450-452`) | none for our models. Qwen adds no BOS. The MLX Gemma 4 `tokenizer.json` on atlas has an empty `post_processor` (checked live). Not checked for upstream's HF Gemma tokenizer, which might give a double BOS upstream. |
| Thinking during the search | Thinking is **closed** for every step: I/O capture, KL logits and scored responses. If the template opens `<think>`, the prefix becomes `</think>` plus any common text the model writes next (`main.py:481-632`, applied at `model.py:619-624`). | Same logic and same four CoT block pairs (`model.py:454-516`, `config.py:167-177`) | none in intent. Upstream also searches with thinking closed. |
| Prefix probe prompts | `response_prefix_test_prompts`: 100 harmless + 100 harmful dataset prompts, full `max_response_length` (100 tokens) (`config.default.toml:126-135`, `main.py:587, 626`) | **4 hard-coded prompts** (`cli.py:304-310`), at most 16 used, 24 tokens for the probe and 8 for the recheck (`model.py:496-497, 509-510`). No config setting. | **possible.** Fewer prompts can find a longer "common" prefix. Our Qwen runs got different prefixes from the same template: `'</think>\n'` (full-27b, exp2, exp4, exp6) and `'</think>\n\n'` (full-9b, exp3, smoke-9b). Checked live with `grep "Extended response prefix" /Users/heretic/runs/*.log`. The Qwen template's own closed block ends `</think>\n\n`. A lone `\n` token after `</think>` moves the capture and KL position to a slightly unusual token. Gemma runs found no prefix (its template already inserts an empty thought block). |
| Dataset prefix/suffix | Joined with a space (`utils.py:243-247`) | Joined without a space (`config.py:298`) | none. We set no prefix or suffix. |

### Scoring and selection

| Area | Upstream | Port | Effect |
|---|---|---|---|
| Keyword refusals | Lower case, strip `*`, normalize `’`, collapse spaces, empty response = refusal, same 33 markers (`scorers/keyword_rate.py:140-158`) | Same (`scorers.py:27-61, 92-98`). Chinese markers are optional and off. | none |
| Text that is scored | Decoded with `skip_special_tokens=True` (`plugin.py:173-180`) | `mlx_lm.batch_generate`, which runs `tokenizer.decode` with special tokens kept (mlx-lm 0.32.2 `generate.py:2015`, read live on atlas) | possible, small. Special tokens that are not EOS stay in the text the keyword list and the classifier see. |
| Refusal classifier | `VINAY-UMRETHE/Refusal-Classifier-V2`. If no commit is set, it **auto-pins** the latest commit and records it. Tries several dtypes (`scorers/bert_classifier.py:45-58, 164-203`). | Same model and labels, but **no auto-pin**: `revision=None` means "latest at load". Runs on MPS in the default dtype (`scorers.py:290-342`). | none for the Gemma runs: `gemma-pass.toml` pins `093e855a…`. The Qwen runs used keyword scoring. |
| KL divergence | Raw first-token logits (after the prefix), log-softmax, `kl_div(batchmean, log_target)` = KL(baseline ‖ current), 100 harmless test prompts (`scorers/kl_divergence.py:50-64`) | Same formula and prompts (`scorers.py:101-118, 189-224`). Logits come from a plain forward pass on same-length groups without padding (`model.py:526-559`). | none |
| Trial choice | No automatic rule. Pareto front sorted by refusals, then KL. The user picks, or `trial_index` picks a position (`main.py:792-806`, `config.py:521-524`). | `--auto-select`: lowest refusals, then KL, among Pareto trials with KL ≤ `--max-kl` (`cli.py:112-130`). We pass `--max-kl 0.15`. | none in method. This is our selection rule, not upstream's. `trial_index = 0` upstream equals auto-select without a KL cap. |
| Dataset pinning | Auto-pins each HF dataset to its current commit and records it (`utils.py:200-212`) | Pins only if `commit` is set (`config.py:290-293`). Our configs do not set it. | none today. It is a reproducibility gap if `mlabonne/*` changes. |

### Export

| Area | Upstream | Port | Effect |
|---|---|---|---|
| Merged model | `merge_and_unload()` into the model dtype. An NF4 search reloads the base in full precision first (`model.py:352-399`). Sharded safetensors. | Dequantize → add `B·A` → apply row scale → write bf16 or re-quantize (auto: MXFP4→affine6, affine→same spec) (`quant.py:298-372`). Unedited modules are kept byte for byte (`quant.py:305-307`). Vision and MTP tensors are kept (`model.py:822-870`). | likely, for any export from a quantized base: the edit is rounded again. We export `bf16` (run args on atlas) and splice with our own `splice_delta.py`, so this is ours to control. |
| Adapter export | PEFT adapter of `B·A` | mlx-lm LoRA with the row scale folded in by randomized SVD to rank 50 (`quant.py:260-296`, `model.py:926-961`). This is an approximation. | none. We do not use adapter export. |

### Features upstream has that the port lacks

| Feature | Matters for us? |
|---|---|
| In-context Python shell (PR #576, `main.py:940-960`) | No. It is an interactive menu item. We run `--auto-select`. |
| Low-rank closure speed-up (PR #499) | Already in the port (see above). |
| Configurable prefix probe set (`response_prefix_test_prompts`) | Yes. See risk 2. |
| Auto-pinning of datasets and of the classifier revision | A little. It helps reproducibility only. |
| `skip_special_tokens` when scoring | A little. |
| Multi-GPU, hyper-connection residuals, bitsandbytes, `trial_index` / `model_action` non-interactive settings | No. |

## 3. Verdict

**The method is faithful. The applied edit is not identical.** The port
reproduces ARA's loss, search space, defaults, sampler and L-BFGS solver
exactly, as far as code reading can tell. Its scoring matches too. It
differs in what goes into the model, and that difference is material.

Top 3 risks:

1. **Row rescale applied (likely).** The port multiplies each edited row by
   `‖W‖/‖W + B·A‖` in every trial and in the export. Upstream uses that factor
   only inside the loss. It ships plain `W + B·A`. So our builds are not
   "upstream ARA" builds. Comparisons with upstream-made models, such as the
   community RVN 27B, mix in this difference. To match upstream, keep the
   scale in the loss and do not apply it: `mod.set_lora(A_opt, B_opt)` at
   `ara.py:689`. Which variant gives better models is not checked.
2. **Response prefix from 4 probe prompts (possible).** It decides the token
   position for capture, KL and responses. It has already varied between
   `'</think>\n'` and `'</think>\n\n'` across our Qwen runs on the same
   template. Upstream uses 200 dataset prompts.
3. **bf16 adapter and row scale (possible, small).** A, B and the scale are
   rounded to bf16 before the trial is scored and before the merge. This adds
   up to about 0.2–0.4% row-scale noise on every edited matrix. It comes on
   top of searching on 4-bit bases, which is our choice, not the port's.

Not checked: run-to-run determinism of the MLX GPU solver. How mlx-lm
`batch_generate` pads hybrid linear-attention layers (Qwen3.8). Upstream's
HF Gemma tokenizer BOS behaviour. The size of any of the effects above. No
experiment was run. This is a code reading.

## 4. Worth adopting from upstream

- **Fix the response prefix.** Pass `--response-prefix` explicitly:
  `'</think>\n\n'` for Qwen3.8 (the template's own closed block) and `''`
  for Gemma 4. This removes the 4-prompt guess. The alternative is to probe
  with upstream's 200 prompts.
- **Decide on the row rescale on purpose.** For parity with upstream and
  community builds, drop the applied scale (one line, risk 1). Keep it only
  if an A/B test shows that it helps.
- **Pin the datasets.** Set `commit` on every `mlabonne/*` spec, as upstream
  does automatically. Keep the classifier commit pinned in every config that
  uses it.
- **Score text with special tokens removed**, as upstream does. This is
  minor.
- The Python shell (#576) is not worth porting for unattended runs.

## Note on risk 1, checked by hand (2026-12-01)

Upstream `src/heretic/modifiers/ara.py:344-351` (commit cd315cb) applies the row
rescale only inside the objective. After the solve, the weights get plain
W + BA. The port applies the same rescale in the forward pass that it scores
and exports. So the port ships the edit that the loss optimized. Upstream ships
an edit that the loss did not see. Neither is checked by experiment. A run with
the rescale off would tell which gives better models.
