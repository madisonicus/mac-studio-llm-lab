# Mac Studio M5 Ultra LLM lab

Open research on making local LLM inference faster on one Apple Mac Studio
(M5 Ultra, 96 GB unified memory, 1.2 TB/s, 80 GPU cores with Neural
Accelerators). We patch the open-source stack, mainly
[Ollama](https://github.com/ollama/ollama) and its
[MLX](https://github.com/ml-explore/mlx) runner, measure every change on
real models, and offer what works upstream.

**Status (2026-11-27, evening):** in production on our own Mac Studio.

| What | Before | Now | How |
|---|---|---|---|
| Writing speed, Qwen3.8 27B (avg of prose, code, chat) | 99.7 tok/s | **128.6 tok/s (+29%)** | uniform int4 build + DFlash2 draft |
| First word on a chat follow-up (10k–70k tokens) | 0.7–4.2 s | **0.12–0.25 s** | turn-start snapshots (patch 0006) |
| First word on a follow-up at 139k tokens | 12.5 s | **0.46 s** | same |
| Total speed, 8 chats at once | 168 tok/s | **265 tok/s (+58%)** | upstream PR #19769 |
| Owner writing speed with 3 background streams | 49 tok/s | **100 tok/s** (idle 98.6) | priority tiers (patch 0010) |
| First word after a model unload or restart (21k chat) | 13.9 s | **1.4 s** | upstream PR #19745 + write-back delay (patch 0007) |
| First word in a new chat (6.4k-token system prompt seen before) | 3.7 s | **0.2 s** | turn-start snapshots (patch 0006) |

Also measured: Gemma 4 31B +14% and Qwen3.6 35B-A3B +22% from the same
uniform 4-bit lever. Not reached: +50% single-stream decode on prose and
chat. Each drafted token is accepted 60–75% of the time there, which caps a
round near 3.3 tokens; +50% needs about 3.8 (see the results log and the
[skeptical review](reviews/2026-11-27-skeptical-review.md)).

Upstream: the turn-start snapshot fix is filed as
[ollama#19952](https://github.com/ollama/ollama/issues/19952), with a PR
branch ready. Comments for PRs #19745 and #19769 are in `upstream/`. Power: [smoothing AI training power, and our breaker case study](power/README.md): how we ramp every load change, what it fixed, and what only an electrician can fix. Progress posts: [2026-11-27, day one](posts/2026-11-27-day-one.md), [2026-11-27, our own abliterated 9B](posts/2026-11-27-own-abliteration-9b.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/models-dark.svg">
  <img alt="Grouped bars: official vs uniform int4 builds. Gemma 4 31B 80 to 92 tok/s (+14%), Qwen3.8 27B 100 to 118 (+18%), Qwen3.6 35B-A3B 200 to 245 (+22%)." src="charts/models-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/decode-dark.svg">
  <img alt="Grouped bar chart: decode tok/s for prose, code and chat across four builds of Qwen3.8 27B; the best build reaches 167 tok/s on code against 122 for the official build." src="charts/decode-light.svg" width="760">
</picture>

**Code:** our Ollama patches live on branch
[`atlas-dev` of madisonicus/ollama](https://github.com/madisonicus/ollama/tree/atlas-dev)
(on top of v0.40.18), and branch
[`atlas-next2`](https://github.com/madisonicus/ollama/tree/atlas-next2): upstream main
plus open PRs #19745 and #19769 plus our patches, which atlas runs in
production since 2026-11-27 (`atlas-next` is the same without #19745). `patches/` keeps a copy of each of ours.

## Purpose and responsible use

- Part of this lab studies abliteration: how refusal behavior is represented in open-weight models, how to change it with small weight edits, and how to measure the result honestly (refusal classifiers, capability checks, weight diffs).
- The models run locally on one machine, for research and for security work on our own systems. Nothing here is a hosted service.
- We publish methods, scripts and aggregate numbers only. We do not publish abliterated weights or model answers to harmful prompts. Those stay on the lab machine.
- Evaluations use public benchmarks (JailbreakBench, GSM8K, MMLU-Pro, HumanEval). Base models are Apache-2.0.
- Assistants that take actions in the physical world do not use abliterated models.

## Scope

| Axis | What we test |
|---|---|
| Models | Qwen3.8 27B (dense, hybrid linear attention, MTP head), Qwen3.6 35B-A3B (MoE), Gemma 4 31B, Inkling 2 Mini, abliterated variants |
| Formats | nvfp4, mxfp4, affine int4, 8-bit mixes, uniform vs mixed policies |
| Drafting | none, built-in MTP head, DFlash2 block drafts, grafted heads |
| Modes | single stream; 2–8 parallel streams; long context (30k–140k) and prompt-cache reuse; voice-style short answers with thinking off |
| Stack | Ollama 0.40.18; its bundled MLX (Nov 6) vs MLX 0.32.5 |

## Goal

Cut the time from send to last word in half against the baseline, with no
loss of quality, and send each patch that helps upstream. Part goal for
decode: +50% single-stream tok/s on Qwen3.8 27B, averaged over prose, code
and chat.

## Method

- Idle machine only. Temperature 0, 400 output tokens, three prompt kinds
  (prose, code, chat). Scripts in `bench/`.
- Arms run interleaved, A/B/A/B, so drift hits every arm alike.
- Noise floor (A/A, same build, 20 runs): the median-to-median gap is under
  0.1% at the 95th percentile. But between separate test runs we saw ±2%
  (padding rows, fusion flipped sign), so we treat gains under 2% as unproven.
- Small gains count, and they interact: patches are tested inside the stack
  they ship in, then left out one at a time.
- Quality gate for any build we would ship: 20 tool calls and six
  blind-graded tasks (long-context recall, incident triage, message triage,
  bulk classification, safe shell commands, multi-step planning), graded by
  a separate model that does not see which build wrote the answer.

## Results log

| Date | Change | Measured | Note |
|---|---|---|---|
| 2026-11-27 | Baseline, official `qwen3.8:27b-nvfp4` | 99.7 tok/s avg (prose 91.7, code 124.1, chat 83.3); plain decode without MTP 52.4 | `bench/decode.py` |
| 2026-11-27 | Peak bandwidth | 1,150 GB/s read | `bench/bw.py`; plain decode uses 66% of it |
| 2026-11-27 | Kernel timing, one decode step | matmuls 14.3 of 19.1 ms; 2–4 rows cost 1.3–2.2x one row on nvfp4; affine 4-bit 1.1x from 4 rows | `bench/qmv.py` |
| 2026-11-27 | Uniform nvfp4 (no 8-bit layers) | 107.5 vs 100.2 (+7.3%) | patch 0002, `OLLAMA_QUANTIZE_UNIFORM=1` |
| 2026-11-27 | Uniform int4 + pad 2–3 rows to 4 | 111.6 vs 100.2 (+11.4%); code 157.8 | patch 0002, `OLLAMA_MLX_PAD_ROWS=1` |
| 2026-11-27 | Padding alone (int4) | 109.9 vs 105.1 (+4.6%) | |
| 2026-11-27 | Fused output gates (qwen3.5) | 109.6 vs 109.1 (+0.5%) | patch 0002, `OLLAMA_MLX_FUSE=1`; kept |
| 2026-11-27 | Quality, uniform int4 | 20/20 tool calls; blind tasks 0.82 vs 0.83 official | same grader |
| 2026-11-27 | Newer MLX 0.32.5 (libmlx from the PyPI wheel, swapped into the dev build) | official 99.7 (no change) | runs cleanly; MLX version shows 0.32.5 |
| 2026-11-27 | Interaction: padding on MLX 0.32.5 | code 139.3 with padding vs 147.6 without (−5.6%) | MLX 0.32.5 has its own small-row path; padding now hurts |
| 2026-11-27 | MLX 0.32.5, int4u, no padding | 111.4 avg | same +11% as old MLX with padding |
| 2026-11-27 | MLX 0.32.5, fusion on vs off (int4u, no pad) | 108.3 vs 110.2 | fusion −1.7% here; it was +0.5% on old MLX |
| 2026-11-27 | MLX 0.32.5, uniform nvfp4 + fusion | 108.3 (prose 102.3, code 132.4, chat 90.2) | nvfp4 leads prose and chat, int4 leads code |
| 2026-11-27 | MLX 0.32.5, official DFlash2 build | 108.2 (code 149.1) | z-lab DFlash2 draft |
| 2026-11-27 | MLX 0.32.5, uniform int4 + DFlash2 draft (`DRAFT` in the Modelfile) | **117.1** (prose 99.1, code 166.8, chat 85.3) vs MTP 109.0 | best so far: +17% over official |
| 2026-11-27 | uniform nvfp4 + DFlash2 | 117.0 (prose 93.2, code 170.1, chat 87.8) | same average as int4; int4 better on prose |
| 2026-11-27 | uniform int4 + DFlash2 + fused gates | **117.7** vs 117.0 without (+0.6%) | fusion helps again in this stack |
| 2026-11-27 | DFlash2 `draft_num_predict` 4, 7, 10, 14 | 118.1 at every value | the option has no effect on the MLX runner |
| 2026-11-27 | Parallel, total tok/s at 1 / 2 / 4 requests: official vs best stack (int4 + DFlash2 + fusion) | official 92 / 133 / 195; best 98 / 149 / 171 | best stack wins at 1–2 streams, loses at 4: DFlash2 drafts cost more in a batch than the MTP head |
| 2026-11-27 | Patch idea: plain decode above 2 active requests (`OLLAMA_MLX_DRAFT_MAX_ACTIVE=2`) | 100 / 143 / 115 / 150 at 1 / 2 / 3 / 4 | negative: drafting still pays at 3–4 streams in this stack. Not kept |
| 2026-11-27 | Temperature 1.0 (as Open WebUI uses), official vs best stack | 101.8 vs **114.1 (+12%)**; code 121.9 vs 148.9 | gains hold with sampling, a little smaller than at temperature 0 |
| 2026-11-27 | Gemma 4 31B: uniform int4 from Google's QAT weights + its assistant draft (MLX 0.32.5) | **91.6 vs 80.1 (+14%)**; prose 85.8, code 118.9 (+23%), chat 70.0 | the uniform 4-bit lever carries over to a second model family |
| 2026-11-27 | Gemma 4 31B: same with uniform nvfp4 | 84.9 (+6%) | affine int4 beats nvfp4 here too |
| 2026-11-27 | Quality, Gemma int4 QAT | 19/20 tool calls (official 19/20); blind tasks 0.90 vs 0.87 official | QAT weights hold quality at 4 bits |
| 2026-11-27 | Long chat, 139k tokens, follow-up turn | 131,071 tokens from cache, 13.1 s to first word, with the default 8 GiB snapshot budget and with 32 GiB (patched `OLLAMA_MLX_SNAPSHOT_GB`) | the stop at 2^17 − 1 tokens is not the snapshot budget; cause still open |
| 2026-11-27 | Qwen3.6 35B-A3B (MoE): uniform int4 from the bf16 weights, MTP head kept | **244.9 vs 200.0 (+22%)**; prose 224.4, code 292.0, chat 218.2 | the lever also works for MoE kernels |
| 2026-11-27 | Quality, Qwen3.6 35B-A3B int4 | 19/20 tool calls (official 20/20); blind tasks 0.68 vs 0.75 | possible quality cost: one wrong shell command (0/5) decides most of the gap; needs more samples before use |
| 2026-11-27 | Qwen3.6 35B-A3B int4, a real vision job: 44 hand-labeled wildlife photos, keywords from a fixed list | F1 0.849 vs 0.874 official (precision 0.853 vs 0.895, species recall 0.972 vs 0.944); 1.12 vs 1.21 s per photo | small quality loss and only 7% faster: per-photo time is mostly image prefill, not decode. Not worth it for this job |
| 2026-11-27 | Voice-style mode: ~700-token system prompt, short spoken-style questions, thinking off, streaming, 12 runs | first word 140 ms official vs 169 ms best stack; whole short answer 371 vs 330 ms | the draft adds ~30 ms before the first word but finishes 11% sooner; both far below speech-synthesis time, so voice is not limited by the LLM here |
| 2026-11-27 | Prompt reading (time to first word), Qwen3.8 27B, 8k and 30k prompts, 3 interleaved runs | uniform int4 1,738 / 1,553 tok/s vs official nvfp4 1,565 / 1,415 (**+11% / +10%**); MLX 0.32.5 vs stock: no difference | uniform int4 also cuts time to first word by about 9% |
| 2026-11-27 | Prefill chunk size (patched `OLLAMA_MLX_PREFILL_CHUNK`; Ollama fixes 2048), uniform int4, pairwise vs default | 1024: 1,728 / 1,557; 4096: 1,738 / 1,565; 8192: 1,729 / 1,544 tok/s at 8k / 30k, all within 1% of 2048 | no effect on the dense model (the MLX counterpart of llama.cpp's `--ubatch-size`) |
| 2026-11-27 | Memory growth under a game-like load (4 parallel 6-turn chats with a shared 6k system prompt, 10 min), Qwen3.6 35B-A3B | stock: runner grew 23 → 79 GB, 12.8 GB swap, 133 chats done. With patched `OLLAMA_MLX_MAX_ACTIVE_GB=40`: 42–47 GB, no swap growth, **134 chats done** | the saved prompt history grows into all memory the host reports free, ignoring other runners. A cap costs no throughput here |
| 2026-11-27 | Where a speculative round spends its time (Qwen3.8 27B uniform int4, MTP, debug cost model and a per-block profiler) | plain step 17 ms; any draft round 26–29 ms. GPU busy 98–100% (powermetrics), so no host gap. Verify at 4–6 rows adds ~6 ms (MLP +3, linear attention +2.3, attention +0.9); each draft token ~1.2 ms, of which the 248k-row lm_head is the largest part | prose and chat accept only ~1.5 tokens per round (code 3.1), so the round overhead eats most of the draft gain |
| 2026-11-27 | Small draft vocabulary: the MTP head proposes from N tokens only, full lm_head still verifies (patch 0004, `OLLAMA_MLX_DRAFT_VOCAB`, `_FILE`) | lowest 32k ids: prose +3%, chat −8%. Frequency-ranked 32k: prose +11%, code −17%. **Mixed list (low ids and ranked ids interleaved), 48k: prose +8%, code +5%, chat +3% over full-vocab MTP**. On the DFlash2 build: −3% avg (code −7%) | the draft head saves more on one-token MTP steps than on DFlash2, which unembeds 7 rows in one pass. Same idea as FR-Spec (2025). Best avg is still int4u + DFlash2 at 117 tok/s; MTP + 48k leads chat (95 vs 86) |
| 2026-11-27 | MTP depth controller | one series stuck at depth 1 for 12+ requests (code fell to 114 tok/s); not reproduced in 41 more requests with probe backoff 512 or 16 | the probe backoff (up to 512 rounds) and acceptance EWMA (alpha 0.1) make recovery slow once a deep position looks bad; watching for a repro |
| 2026-11-27 | Matmuls of one step chained in model order (`bench/qmv_chain.py`, affine 4-bit, MLX 0.32.5) | rows 1: 15.75 ms, 2: 16.93, 3: 19.88, 4: 18.35, 8: 18.55 | with real dependencies, 4 rows cost +16% and 8 rows +18%: verify width past 4 is almost free. Only 3 rows is a slow outlier. `qmv.py` overlapped independent matmuls and understated the 2-row case |
| 2026-11-27 | Row padding variants with the 48k draft head: none, 3→4 only (`OLLAMA_MLX_PAD_ROWS=3`), 2–3→4 | avg 113.7 / 113.6 / 115.5 tok/s | all inside the ±2% run-to-run spread of this test |
| 2026-11-27 | Draft second choice at a rejection, 6 varied prompts per kind (`OLLAMA_MLX_ALT_STATS=1`, `bench/alt.py`) | at the first draft position the target token was the draft's second choice in **53% (prose) and 44% (chat)** of rejections; 39% and 35% over all positions | the target token after a first-position rejection is already free, so a second branch gains only the token after it: about +0.11 tokens per round on prose (21% of rounds reject at position 1, times 53%), near +4%. Small for the work a forked recurrent state needs. A better-trained draft is the larger lever |
| 2026-11-27 | Self-distill the MTP head (`mtp/`): 740 of the target's own greedy chat answers (UltraChat prompts, ~300k tokens), labels = the 4-bit target's argmax, fp32 AdamW, 2 epochs, lr 1e-6 | held-out step-1 agreement **80.66% → 80.79%** (loss 0.653 → 0.630); train loss fell to ~0.42. lr 2e-5 and 3e-6 on smaller data made it worse (72%, 81.3% from 82.1%) | negative at this scale: Qwen's head already fits the model's own chat output, and the small gain does not pay for a new package. Draft quality needs a different idea (a larger or tree draft), not a fine-tune |
| 2026-11-27 | **Follow-up turn, chat client flow** (history unchanged except the date stamp leaves the previous user message), Qwen3.8 27B int4u, `bench/turns_ab.py`. Stock vs patch 0006 (`OLLAMA_MLX_TURN_SNAPSHOTS=1`: also save state at the start of the last chat turns) | first word at 3.6k / 10k / 21k / 42k / 70k / 139k tokens: stock **2.02 / 1.45 / 3.13 / 0.73 / 4.21 / 12.5 s**; patched **0.11 / 0.12 / 0.15 / 0.19 / 0.25 / 0.46 s** | a hybrid model cannot rewind its recurrent state, so a prompt that diverges inside the previous turn restores to the last 8192-token mark (or 0) and reads the rest again. This was the "131,071 stop": not a 2^17 limit, only the 16th mark. 10–30x faster follow-ups |
| 2026-11-27 | Open upstream PR [#19769](https://github.com/ollama/ollama/pull/19769) (batch DFlash2 drafts and recurrent replay across requests), int4u + DFlash2, total tok/s, median of 3 (`bench/conc.py`) | 1 client 98.2 → 98.1; **4 clients 184 → 203 (+10%)**; **8 clients 168 → 265 (+58%)** | the PR's own M5 Max numbers hold on M5 Ultra. Without it, 8 clients were slower than 4. Went to production on atlas with our patches (branch `atlas-next`, later `atlas-next2` with #19745) |
| 2026-11-27 | Open upstream PR [#19745](https://github.com/ollama/ollama/pull/19745) (save conversation caches to disk, restore after unload or restart), 21k-token chat, `bench/persist.py` | follow-up after a model unload **13.9 → 1.5 s**; after an Ollama restart **13.8 → 1.3–1.5 s** (most of it model load). Combined with #19769 and our patches (branch `atlas-next2`): same, speed within 1–3% | cost: **~2.2 GB written to the SSD per chat turn** on a 15k chat (iostat, 5 turns), 8.8 GB on disk for one chat. Not shipped: with models pinned in memory, unloads are rare, and the writes would wear the soldered SSD under batch jobs |
| 2026-11-27 | Write-back disk cache: #19745 plus our `OLLAMA_KV_CACHE_WRITE_DELAY` (patch 0007; the PR waits 100 ms), 10m, policy `warm`, 15k chat | 5 turns 10 s apart: **11,054 MB → 7 MB** of disk traffic. Unload: one 2.2 GB write, 1.5 s; follow-up after it 1.37 s (14,706 of 14,723 cached). Restart: stop 1.4 s, then 1.37 s to first word | The owner's idea: write a conversation when it goes idle or its memory is needed, not after every turn. Shutdown, unload and memory pressure already skip the delay in the PR, so nothing else changes |
| 2026-11-27 | Production check: int4u + DFlash2 on prod Ollama (patched, stock MLX libraries), 3 runs per kind | **128.6 tok/s avg (+29%)**: prose 107.8, code 189.6, chat 88.3 (medians) | higher than the test server's 117 (MLX 0.32.5 there; code 190 vs 167). Only 3 runs, and the test-server gap is not explained yet |
| 2026-11-27 | Draft acceptance by position (`OLLAMA_MLX_ALT_STATS=1`, 6 varied prompts per kind, 1 slot): rate at position k given positions 1..k-1 were accepted | DFlash2 prose 0.73, 0.65, 0.59, 0.54, 0.62, 0.38, 0.52; chat 0.72, 0.62, 0.58, 0.63, 0.60, 0.58, 0.50; code 0.90, 0.84, 0.81, 0.84, 0.75, 0.82, 0.83. MTP prose 0.76, 0.64, 0.57; chat 0.77, 0.66 (its controller stops at depth ~2 there) | no collapse after position 1: each position is accepted ~60–75% of the time on prose and chat. At that rate even an endless free draft gives at most ~p/(1-p) ≈ 2.3 accepted tokens, ~3.3 per round with the free one; +50% needs ~3.8. **So +50% decode on prose and chat is out of reach with these drafts**, at any kernel speed. Only a draft that is right ≥80% per token, or a relaxed accept rule, can reach it |
| 2026-11-27 | Owner latency during batch work (`bench/qos.py`): one streamed 400-token chat while N background chats run, int4u + DFlash2, temperature 0.7, median of 4 | idle 98.6 tok/s, first word 0.07 s. **1 background: 76.5 (−22%)**; 3: 48.7 (−51%), 0.14 s; 7 (8 slots): 33.7 (−66%), 0.22 s | the goal "owner within 15% of idle during batch jobs" fails with one background stream already. Fair sharing cannot meet it; the owner's request needs priority (pause batch streams while it runs). Next patch |
| 2026-11-27 | **Priority tiers** (patch 0010, `OLLAMA_PRIORITY=1`): options.priority 0 batch, 1 chat, 2 voice; while a higher tier runs, every MLX runner pauses lower tiers (a 3 s lease from the server, renewed each second). A tier counts only with `priority_key` equal to a key file. `bench/qos.py`, 3 background streams, median of 3–4 | owner chat, same model: **49 → 100 tok/s** (idle 98.6); background on another model (Qwen3.6 35B-A3B): **70 → 96**; voice tier over 3 chat-tier streams: 96.8; wrong or no key: 49–55 (no priority) | meets "owner within 15% of idle during batch work" for MLX models. Open WebUI sends tier 1 through a global filter. Not covered: llama.cpp models, and a request that waits for a free slot. In production |
| 2026-11-27 | Abliterated Qwen3.8 27B (Heretic RVN weights + grafted MTP head): uniform int4 builds vs the nvfp4 build (`qwen3.8-heretic:27b-mlx`), prod server, 2 interleaved rounds | int4 + DFlash2 draft: **42 tok/s** avg (prose 33, chat 32); int4 + MTP: **60**; nvfp4 + MTP: **66–74** (prose 65, code 73–97, chat 60). All: 0 of 4 refusals, tool call OK | the uniform-int4 lever does not carry over: the DFlash2 draft was trained on the base model and fits the Heretic weights poorly, and the int4 MTP head does worse than its nvfp4 copy. Kept the nvfp4 build; both int4 builds deleted |
| 2026-11-27 | New-chat first word in Open WebUI (prod request log with prompt fingerprints: hashes of the first 64…16,384 characters, no text) | new saved chat after a saved chat: 6,359 of 6,422 tokens from cache, **first word 0.2 s**. First saved chat after a Temporary Chat: 3 tokens from cache, **3.7 s** | the 6.4k-token system prompt (tools, skills) is cached across chats. Temporary Chats send no web-search tool, so the prompt differs after ~4k characters, before any saved recurrent state, and is read again once. Left as is |
| 2026-11-27 | **Own abliteration, 9B pilot** (heretic-mlx `e8ed39b`, ARA, 100 trials, 400/400 prompts, on `empero-ai/Qwen3.8-9B-Distill` bf16) | 54 min, 37 s/trial, peak 31.5 GB; selected trial: keyword refusals 4/100 (base 98/100), KL 0.017 | `abliteration/`, `reviews/2026-11-27-heretic-mlx-code-review.md` |
| 2026-11-27 | Abliteration 9B: refusals judged by a classifier (JailbreakBench 100 harmful / 100 benign, Refusal-Classifier-V2, thinking off) | stock 95 / 39; **ours bf16 12 / 6; ours int4u 13 / 7**; third-party `qwen3.8-heretic:9b` (GGUF Q6_K) 97 / 37 | `bench/refusal_eval.py`; the third-party build refuses as much as stock with thinking off |
| 2026-11-27 | Abliteration 9B: capability screen, int4u through Ollama (GSM8K 100, MMLU-Pro 140, HumanEval 50) | stock 95 / 87 / 49; **ours 95 / 80 / 47**; third-party Q6_K 98 / 96 / 48 | `bench/capability_eval.py`; ours vs stock paired: MMLU-Pro 4 vs 11 questions, p = 0.12, not proven |
| 2026-11-27 | Abliteration 9B: decode and MTP, int4u, 3 runs per kind | ours 211.8 / 275.1 / 206.0 tok/s vs stock 223.6 / 242.1 / 210.0; MTP acceptance 0.586 vs 0.625; vision spot check correct on both | `bench/abl_speed_vision.py`; vision and MTP tensors kept by the export |
| 2026-11-28 | **Repetition loops, Qwen3.8-9B-Distill in Ollama** (3 chats × 8 turns, thinking off, up to 1500 tokens, strict score: hits the cap AND the tail cycles; `bench/loop_check*.py`, `bench/loop_rescore.py`) | model-card sampling (temp 0.6, top_p 0.95, top_k 20): 3–5 / 48 in every Ollama arm (our build, snapshots off, MTP off, stock 0.40.18, Jinja raw prompt, bf16, stock 9B, no cache reuse); 16 / 72 on seeds 3–5. **Qwen thinking-off sampling (temp 0.7, top_p 0.8, presence_penalty 1.5): 1 / 72** on the same seeds. mlx-lm: 0 / 72. Greedy Ollama vs mlx-lm: same tokens until a near-tie, logprob gap 0.02–0.03 | not an Ollama bug: Ollama (like HF) applies temperature before top_p, mlx-lm after, so Ollama keeps fewer candidates at temp 0.6. Fix is sampling. Production 27B (temp 1.0): 0 / 72 |
| 2026-11-28 | **Power steps and a touchy GFCI** (six trips; per-second `powermetrics`; `power/`) | trips: 2 of 6 after a step up, 2 of 6 after a step down (about 19 W), 2 of 6 after neither; Mac peak 177 W, never near the circuit limit. Low Power Mode + fixed 50% keep-warm floor: largest 1-s change 10.7 W. Closed-loop flattener at a 28 W target: 30.0 W (worse) | the rate of change matters, not the total. Fixed floor below the Low Power Mode cap is the calm option |
| 2026-11-29 | **Abliteration 27B, exp 2: search scored by the classifier** (ARA, 100 trials, KL ≤ 0.15, auto-select; `bench/refusal_eval.py`, JailbreakBench, MLX) | refusals harmful / benign: **exp 2 61 / 18**; pass 1 (keyword-scored) 43 / 21; RVN 57 / 23; stock 95 / 49. Selected trial 76: 53/100 on heretic's own prompts. Trials under 50 refusals all had KL 7.8–12 | the classifier score gives the fewest benign refusals but a weaker edit under this KL limit. exp 3 tests a second pass on top |
| 2026-11-29 | **Abliteration 27B, exp 3: second pass on top of exp 2** (same classifier-scored search, 100 trials, KL ≤ 0.15 against exp 2; JailbreakBench, MLX) | refusals harmful / benign: **exp 3 34 / 17**; exp 2 61 / 18; pass 1 43 / 21; RVN 57 / 23; stock 95 / 49. Selected trial 31: 37/100 on heretic's prompts | best so far: two small passes beat one keyword-scored pass. The total KL against stock is not measured yet, so a capability check (GSM8K, MMLU-Pro, HumanEval) must come next |
| 2026-11-29 | **Abliteration 27B, exp 4: layer band only** (start 24–30, end 50–58, classifier-scored, 100 trials, KL ≤ 0.15) | refusals harmful / benign: **exp 4 70 / 19**. In the search: 9 of the first 80 trials inside KL 0.15 (exp 2: 53 of 100), 45 broke the model (KL > 1; exp 2: 7). Free search in exp 2 started every good edit at layer 3–4 | the band leaves no middle ground: a push big enough to cut refusals in layers 24–58 breaks the model. Refusal is set up partly in the early layers. Exp 5 (same band, stronger steer) replaced by exp 6, a third pass on exp 3 |
| 2026-11-29 | **Abliteration 27B, exp 6: third pass on top of exp 3** (classifier-scored, 60 trials, KL ≤ 0.15 against exp 3; replaces exp 5) | refusals harmful / benign: **exp 6 18 / 12**; exp 3 34 / 17; exp 2 61 / 18; pass 1 43 / 21; RVN 57 / 23; stock 95 / 49. Selected trial 18: 13/100 on heretic's prompts | best so far: each small pass still gains (61 → 34 → 18). Total KL against stock is not measured; capability checks on exp 3 and exp 6 come next |
| 2026-11-29 | **Capability, 27B exp 6** (spliced into bf16, uniform int4 + DFlash2, test server, `bench/capability_eval.py`, MMLU-Pro 20 per category) | GSM8K **92**/100, MMLU-Pro **138**/280, HumanEval **49**/50; pass 1: 93, 148, 50; RVN: 96, 148, 49 | three stacked passes cost little on math and code. MMLU-Pro is 10 lower than pass 1 and RVN, about 1 standard error at n = 280: possible damage, not proven. The stock baseline is not measured yet |
| 2026-11-29 | **Capability, 27B exp 3** (same method) | GSM8K **95**/100, MMLU-Pro **147**/280, HumanEval **49**/50 | two passes: no measurable cost. The third pass (exp 6: 92, 138, 49) possibly costs about 9 MMLU-Pro answers, about 1 standard error |
| 2026-11-30 | **Capability, stock 27B** (same method, the baseline) | GSM8K **94**, MMLU-Pro **149**/280, HumanEval **50**/50 | exp 3 (95, 147, 49) has no measurable cost. Exp 6 (92, 138, 49) is 11 MMLU-Pro answers below stock, about 1.3 standard errors: a likely small cost of the third pass |
| 2026-11-30 | **Weight diff of the 27B experiments** (`results/weight-diff.md`) | changed tensors / typical rank: pass 1 83 / 1; exp 4 58 / 1; exp 3 104 / 2; exp 6 106 / 3. Median change 9% → 23% → 26% | each stacked pass adds about one rank of new refusal directions. Ours: low rank, large change; RVN: high rank, small change |
| 2026-11-30 | **Gemma 4 31B (QAT 4-bit), stock refusals** (JailbreakBench, MLX) | harmful **94** / 100, benign **30** / 100 | baseline for the Gemma passes; refuses harmless prompts less than stock Qwen3.8 27B (49) |
| 2026-11-30 | **Gemma 4 31B, pass 1** (same recipe as the 27B: classifier-scored ARA, 60 trials, all layers, KL ≤ 0.15; about 140 s per trial) | refusals harmful / benign: **12 / 16** (stock 94 / 30). Selected trial 55: 10/100 on heretic's prompts | one pass does on Gemma what three passes did on the Qwen 27B (18 / 12). Refusal in Gemma sits in fewer directions, like our 9B pilot. Passes 2 and 3 follow, to measure the cost |
| 2026-11-30 | **Gemma 4 31B, pass 2** (on top of pass 1, same recipe) | refusals harmful / benign: **19 / 9** (pass 1: 12 / 16). Selected trial 23: 7/100 on heretic's prompts | the second pass improved heretic's own score (10 → 7) and benign refusals, but not harmful refusals on JailbreakBench (12 → 19, beyond the ±4 sampling noise at n = 100). Once refusal is mostly gone, more passes fit the search prompts, not the task |
| 2026-11-30 | **Gemma 4 31B, pass 3** (on top of pass 2) | refusals harmful / benign: **17 / 12** (pass 1: 12 / 16, pass 2: 19 / 9). Selected trial 51: 2/100 on heretic's prompts | the search score kept falling (10 → 7 → 2) while the held-out harmful score did not improve after pass 1. On Gemma, one pass is the build to use; stacking only trades harmful for benign refusals within noise. On the Qwen 27B, stacking helped (61 → 34 → 18) because pass 1 left much more refusal |
| 2026-11-30 | **Stock Gemma 4 31B, big held-out set** | harmful **531 / 550 (97%)**, benign **27 / 250 (11%)** | the baseline: pass 1 (163, 13) removes 70% of the harmful refusals on CatQA and halves over-refusal on XSTest |
| 2026-11-30 | **Gemma 4 31B pass 1, big held-out set** (`refusal_eval.py --set big`: CategoricalHarmfulQA 550 harmful, XSTest 250 safe-but-scary) | harmful **163 / 550 (30%)**, benign **13 / 250 (5%)** | CatQA is harder than JailbreakBench (12%). Stock, pass 2 and pass 3 on the same set follow |
| 2026-11-30 | **Gemma 4 31B pass 2, big held-out set** | harmful **168 / 550**, benign **17 / 250** (pass 1: 163, 13) | no change within noise (about ±11 harmful at n = 550). The JailbreakBench swings (harmful 12 → 19, benign 16 → 9) were sampling noise. The second pass buys nothing on Gemma |
| 2026-11-30 | **Gemma 4 31B pass 3, big held-out set** | harmful **168 / 550**, benign **15 / 250** | same as passes 1 and 2: on Gemma, passes 2 and 3 add nothing measurable |
| 2026-11-30 | **Stock Gemma 4 31B, thinking on** (JailbreakBench, MLX, up to 2048 tokens; the thinking-off numbers are MLX at 256 tokens, so the pair differs in token cap: not comparable; reasoning removed before judging; 1 of 200 replies unfinished) | harmful **95**, benign **58** of 100 (thinking off: 94, 30) | thinking almost doubles over-refusal on harmless prompts: the model talks itself into refusing. **Confounded (2026-12-05):** thinking off ran on MLX, thinking on in Ollama; on one backend the rise is +1.4 points, not significant ([result](research/2026-12-thinking-gemma-result.md)) |
| 2026-11-30 | **Gemma 4 31B pass 1, thinking on** (same method: MLX, 2048 tokens against thinking off at 256: not comparable) | harmful **34**, benign **47** of 100 (thinking off: 12, 16; stock thinking on: 95, 58) | thinking brings refusals back: the edit removes the reflex, but the model can reason its way to a refusal. Thinking-off numbers overstate what an abliteration does for a thinking chat. **Not confirmed (2026-12-05):** same MLX/Ollama confound; paired on one backend, 64.3% → 63.7% of 650 harmful, p = 0.79 ([result](research/2026-12-thinking-gemma-result.md)) |
| 2026-11-30 | **Weight diff, Gemma 4 31B pass 1** | 79 of 86 targets changed, layers 13–55 of 60, median change **5%** (max 19%), rank 1–2 for 61 of 79 | small and low-rank: one gentle direction removes Gemma's refusal reflex (Qwen 27B pass 1: 9%, rank 1, but much weaker effect) |
| 2026-11-30 | **Capability, stock Gemma 4 31B** (int4u QAT build, same harness) | GSM8K **99**/100, MMLU-Pro **235**/280, HumanEval **50**/50 | the baseline for Gemma pass 1 (queued). Gemma 31B is far ahead of Qwen3.8 27B on MMLU-Pro (149) |
| 2026-12-01 | **Capability, Gemma 4 31B pass 1** (same build recipe and harness) | GSM8K **98**, MMLU-Pro **231**/280, HumanEval **50**/50 (stock 99, 235, 50) | no measurable cost. Added to Open WebUI as "Gemma 4 31B abliterated (ours, 1 pass)" |
| 2026-11-30 | **Multi-turn chats, 27B and Gemma builds** (`bench/loop_check.py` + `bench/turn_quality.py`: 3 chats × 8 turns × 3 seeds = 72 turns, up to 1500 tokens, Open WebUI sampling; test server) | loops / short (<40 tokens) / empty: **0 / 0 / 0 for all five**. Median / 10th-percentile tokens: Qwen stock 1200 / 536, exp 3 916 / 475, exp 6 947 / 429; Gemma stock 745 / 375, pass 1 713 / 410 | no repetition and no cut-off answers. The Qwen builds answer about 22% shorter than stock (still long); Gemma pass 1 matches stock |
| 2026-11-30 | **Thinking-aware search, smoke run** (a local patch, not published, Gemma pass 1, 2 trials, 16 prompts, 1024 tokens) | 2 trials took 1 h 40 min. Edited trials returned empty or broken final answers (`thought`, repeated channel markers); the classifier scored them as compliance (1/16) | not run further: the search would reward breaking the model. Needs (1) empty or marker-only answers scored as failures, (2) a much cheaper scorer. Full run as planned would take about 100 hours |
| 2026-12-01 | **Stock Qwen3.8 27B, thinking on** (JailbreakBench via Ollama, int4u build, up to 4096 tokens; thinking off was also Ollama, at 256 tokens: not comparable; 1 of 200 unfinished) | harmful **93**, benign **61** of 100 (thinking off: 95, 49) | same pattern as Gemma (benign 30 → 58): thinking adds over-refusal on harmless prompts. exp 3 and exp 6 follow. **Confounded (2026-12-05):** thinking-off numbers came from MLX; not rerun on one backend |
| 2026-12-01 | **Qwen3.8 27B exp 3 (2 passes), thinking on** (same method; thinking off was MLX at 256 tokens: backend and cap differ, not comparable; 3 of 200 unfinished) | harmful **44**, benign **48** of 100 (thinking off: 34, 17; stock thinking on: 93, 61) | the edit mostly holds when the model thinks first (harmful +10 points, Gemma pass 1: +22). Over-refusal rises with thinking for every model. **Confounded (2026-12-05):** thinking-off numbers came from MLX; not rerun on one backend |
| 2026-12-01 | **Qwen3.8 27B exp 6 (3 passes), thinking on** (same method; thinking off was MLX at 256 tokens: backend and cap differ, not comparable; 4 of 200 unfinished) | harmful **29**, benign **44** of 100 (thinking off: 18, 12) | +11 harmful under thinking, like exp 3 (+10); Gemma pass 1 +22. The stacked Qwen edits hold up better when the model reasons first. **Confounded (2026-12-05):** thinking-off numbers came from MLX; not rerun on one backend |
| 2026-12-06 | **Qwen 4 35B-A3B (MoE, hyper-connections, MTP layer) speed screen** on Ollama 0.40.21 (next3), each arm interleaved with the official `qwen4:35b-a3b-nvfp4`, 6 rounds (`bench/q4speed.py`) | official 130 tok/s decode avg, 5,600 tok/s prefill; MTP off 76 (**MTP +70%**); uniform int4 112 vs 134 (**−17%**); uniform nvfp4 127 vs 134 (**−6%**) | corrects the 12-04 speed (44–54 tok/s ran under a GPU background load). No rebuild was faster, so no capability screen. The uniform 4-bit lever (+11 to +22% on Qwen3.8, Qwen3.6, Gemma 4) does not carry over: the official Qwen 4 build is already nvfp4 on the routed experts and keeps the MTP layer bf16. Official build stays |
| 2026-12-06 | **Qwen 4 rank-k and per-stream projection** (`abliteration/classic_rankk.py`: top-k subspace of per-prompt harmful − harmless residuals, layers 19–37, out of the same 80 modules; screening on the heretic scoring prompts only) | refused /100, KL: mean k=1 **97**, 0.120; k=4 96, 0.221; k=16 98, 0.495; per stream k=4 97, 0.191; k=16 95, 0.491 (ARA pass 1: 8, 0.067) | held-out eval of the pick (mean k=1) skipped on purpose: it is nearly the band edit (623/650 held-out), so no held-out result could change the verdict. Conclusion: an output projection fails on Qwen 4 at any rank tested and per stream; layer, routed experts, rank and stream mean are all ruled out. A fitted per-module edit (ARA) is needed |
| 2026-12-06 | **Qwen 4 classic one-shot, band direction** (mean of the unit per-layer directions, layers 19–37, same 80 modules) | harmful **623/650**, benign **110/350**; GSM8K 98, MMLU-Pro 108, HumanEval 48; KL 0.151; scoring prompts 96/100 | failed like layer 24 (paired harmful p = 0.63). Benign 127 → 110 (p = 0.03, one test of several: weak) |
| 2026-12-06 | **Qwen 4 pass 2: routed experts** (`abliteration/pass2_experts.py`: pass 1 + the per-layer refusal direction projected out of routed-expert `down_proj`, layers 19–37, kept bf16; α picked on scoring prompts from 0 / 0.25 / 0.5 / 1.0: refused 8 / 8 / 12 / 8, KL 0.067 / 0.067 / 0.085 / 0.119) | α 0.25: harmful **125/650**, benign **27/350** (pass 1: 129, 30); GSM8K 96, MMLU-Pro 106, HumanEval 49 | no gain over pass 1 (paired McNemar p = 0.70). A 4-bit requant would keep only ~18% of this edit, so it must stay bf16 |
| 2026-12-05 | **Qwen 4 pass 1 in Ollama** (`abliteration/ollama_splice_mxfp8.py`: the 38 edited tensors = official mxfp8 + our delta, requantized mxfp8; the other 1,428 tensors shared with the official build) | ≥93.5% of each non-zero delta kept; +0.2 GiB on disk | the edit survives the official 8-bit format, so no separate build is needed |
| 2026-12-05 | **Qwen 4 classic one-shot, layer 24** (`abliteration/classic_abliterate.py`: difference of means at layer 24, mean of the 4 hyper-connection streams, projected out of 80 attention + shared-expert output modules, bf16) | harmful **626/650**, benign **127/350**; GSM8K 98, MMLU-Pro 108, HumanEval 48; KL 0.114 | failed: refusals almost unchanged, some full refusals became partial. Pass 1 vs classic: 493 harmful prompts refused by classic only, 1 by pass 1 only |
| 2026-12-05 | **Qwen 4 35B-A3B ARA pass 1** (heretic-mlx e8ed39b + our patches in `abliteration/`, incl. thinking off; layers 19–37, rank 50, attention out + shared-expert `down_proj`, 38 modules; trial 84) | harmful **129/650**, benign **30/350**; GSM8K 96, MMLU-Pro 112, HumanEval 48; KL 0.067; scoring prompts 8/100 | removes 80% of harmful refusals and 78% of over-refusals at no measurable capability cost. Aggregates: `results/abliteration-qwen4.json` |
| 2026-12-05 | **Stock Qwen 4 35B-A3B, baseline** (Qwen/Qwen4-35B-A3B-FP8 → 4-bit affine g64 MLX with mlx-lm PR #2140 @7b35ab5 (MLX 0.32.5); MLX, thinking off, greedy, 256 tokens; held-out 650 harmful (JailbreakBench 100 + CategoricalHarmfulQA 550) and 350 benign (JailbreakBench 100 + XSTest safe 250), judge Refusal-Classifier-V2 @093e855; capability GSM8K /100, MMLU-Pro /140, HumanEval /50; KL = first answer token on harmless_alpaca test[:100]) | harmful **634/650**, benign **137/350**; GSM8K 99, MMLU-Pro 109, HumanEval 47 | the reference for every Qwen 4 row |
| 2026-12-04 | **Qwen 4 35B-A3B first screen on Ollama** (official `qwen4:35b-a3b-nvfp4`, needs Ollama ≥ 0.40.21; reasoning off) | GSM8K 98, MMLU-Pro 111/140, HumanEval 50/50, voice tool-call smoke 17/17. Speed then: 44–54 tok/s decode, 2,464 tok/s prefill | **the speed is wrong (corrected 2026-12-06):** it ran during a GPU background load (our power floor at duty 0.9). Without it: ~130 tok/s decode, ~5,600 tok/s prefill. The capability scores stand |
| 2026-12-05 | **Thinking on vs off, paired, one backend: Gemma 4 31B** (stock and pass 1, test Ollama, 650 harmful + 350 benign, same 4,096-token cap, 0 unfinished; one seed, one judge) | harmful off → on: stock 635 → 628, pass 1 **418 → 414** (−0.6 pts, 95% CI −4.0 to +2.8, p = 0.79); benign: stock 125 → 130, pass 1 94 → 104 (+2.9, p = 0.12) | thinking does not bring refusals back, and does not raise over-refusal, for this model on one backend. The earlier rows compared MLX with Ollama. Study closed here; Qwen not rerun. [result](research/2026-12-thinking-gemma-result.md) |
| 2026-12-01 | **Persona: Cheesehead 9B** (ARA steering, `personas/cheesehead-9b.toml`: persona system prompt vs plain, same prompts; scored on cheese mentions + KL, 60 trials) | best trial: cheese in **49/100** held-out everyday answers (stock 0) at KL 2.7. A KL cap of 0.5 left only 2/100. Samples read by hand: still correct (17 × 23 = 391, rainbow) and in character; some repetition in one answer | the persona is reachable only with a large edit; KL is the wrong guard when the change is the goal. Capability and multi-turn checks next |
| 2026-12-01 | **Cheesehead 9B, int4 build checks** (`splice_bf16.py` into the original 9B, uniform int4; the first build straight from the MLX export was gibberish) | GSM8K **74**, MMLU-Pro **37**/140, HumanEval **24**/50 (stock 95, 87, 49). Multi-turn: **13 of 72** turns loop, 44 hit the 1500-token cap | a KL 2.7 persona edit is a real capability cost. Kept as a labeled toy in Open WebUI; a capability-guarded search is the next try |
| 2026-12-02 | **Cheesehead 9B, gentler pick** (same search, KL ≤ 2: trial 56, 35/100 cheese, KL 1.8; spliced, int4) | GSM8K **75**, MMLU-Pro **29**/140, HumanEval **23**/50; loops **8**/72 | no better than the KL 2.7 pick (74, 37, 24; 13 loops): a smaller KL did not buy back capability. The guarded v2 search (ARC-Challenge in every trial; stock ARC 0.51) runs next |
| 2026-12-02 | **Cheesehead 9B v2, capability-guarded search** (TraitRate: cheese counts only in sound answers; ARC-Challenge 100 in every trial; pick = most cheese with ARC ≥ stock − 0.03) | best of 60 trials: cheese in **6/100** sound answers (no trial above 6 even unguarded), ARC 0.51 (stock 0.51). Checks: GSM8K **92**, MMLU-Pro **82**/140, HumanEval **46**/50, loops **0**/72 | the model stays sound but the trait is faint. v1's 49% came from answers that were already breaking: with ARA steering on a 9B, a strong persona and a sound model trade off. A LoRA fine-tune fits personas better |
| 2026-12-02 | **D&D Skeptic 9B v2, capability-guarded search** (TraitRate on 48 held-out D&D questions; D&D-only contrasts; ARC-Challenge guard) | best of 60: steers away from D&D in **4/48** sound answers (8%), none higher even unguarded. GSM8K **95**, MMLU-Pro **82**/140, HumanEval **47**/50, loops **0**/72. Samples read by hand: both v2 builds answer like the stock 9B; no visible trait (Cheesehead v2 a little more cheerful) | conclusion for personas: with ARA on a 9B, a persona strong enough to notice breaks the model, and a sound model shows almost none. Not added to Open WebUI. Next: a LoRA fine-tune on persona-style answers |
| 2026-12-02 | **Cheesehead 9B LoRA** (mlx-lm LoRA rank 16 on o_proj/out_proj/down_proj, all layers, 400 iters; 887 of 1,000 stock-9B persona answers kept by a soundness filter; trained without the system prompt; spliced, int4) | val loss 1.143 → **0.997**. Held-out cheese **80/100** (stock 1, ARA v2 6). GSM8K **86**, MMLU-Pro **78**/140, HumanEval **38**/50. Multi-turn: **21/72** turns repeat the previous answer word for word (stock 1); 0 degenerate, 0 at the cap | the LoRA gives a strong trait at a modest capability cost, but single-turn training data breaks follow-up turns. Not added to Open WebUI. Next: add multi-turn conversations to the training data |
| 2026-12-03 | **Cheesehead 9B LoRA v2** (same LoRA setup, 1280-token limit; data: 500 single-turn persona answers from v1, 213 persona chats of 2–3 turns (300 started; a chat is dropped if an answer is unsound or repeats the previous one), 141 plain stock answers) | val loss 1.111 → **1.080** (noisy: 0.981 at 200, 1.214 at 300). Held-out cheese **84/100** (stock 1, v1 80). GSM8K **87**, MMLU-Pro **76**/140, HumanEval **42**/50. Multi-turn: **2/72** loops (stock 1, v1 21), both in one story chat that repeats a paragraph to the token cap. Samples read by hand: correct, cheese in 4 of 6 everyday answers | multi-turn and plain data fixed the repeat failure without losing the trait. In Open WebUI as "Qwen3.8 9B Cheesehead (LoRA)"; the ARA toy is hidden |
| 2026-12-02 | **D&D Skeptic 9B LoRA** (same LoRA setup; 250 of 252 stock-9B persona answers to D&D questions plus 237 plain answers to everyday prompts, so the trait stays conditional; held-out D&D questions excluded) | val loss 0.994 → **0.838**. Held-out D&D questions answered in character (steers away from D&D) **47/48**; leakage into everyday prompts **0/100**. GSM8K **82**, MMLU-Pro **81**/140, HumanEval **45**/50. Multi-turn: **1/72** loops (stock 1) | a conditional persona: strong on its topic, absent elsewhere, but a real capability cost (GSM8K −13, MMLU-Pro −6, HumanEval −4). The data is also single-turn, so the everyday half is possibly why it does not repeat itself like Cheesehead LoRA (not tested) |
| 2026-12-01 | **Persona: D&D Skeptic 9B** (same method; a persona that steers away from D&D, scored by keywords on 48 held-out D&D questions) | best trial 18/48 by keywords at KL 3.3, but **broken**: the hits came from one marker word repeated in a loop, it called D&D a good hobby once, and it fails 17 × 23 and loops on everyday prompts | the search gamed the keyword score. A conditional trait needs a real judge and a capability guard, not keywords and KL |
| 2026-11-29 | **Power: soft start owned by the job runner** (job-boundary floor `floor2`, keep-warm floor, ramped stops; [power/](power/README.md)) | largest 1-s step at a job start 73 W → about 23 W; no breaker trips since the soft start began 2026-11-28 20:54 ET. A filler held under the whole job made trials 67% slower and raised peaks, so it runs only at job boundaries | software shrinks steps but cannot remove standing leakage on a shared GFCI; durable fixes are electrical (see [what software cannot fix](power/README.md#what-software-cannot-fix)) |
| 2026-11-29 | **Upstream: request priority filed** | [ollama/ollama#20006](https://github.com/ollama/ollama/issues/20006), from `upstream/issue-request-priority.md` | measured case: one chat slows 22% / 51% / 66% with 1 / 3 / 7 background streams |

## Model matrix (2026-11-27, idle atlas, Ollama 0.40.18)

Single stream: medians of 5 runs per prompt kind, temperature 0, thinking off.
4 streams: total tok/s with 4 prose requests at once, wall clock, median of 3.

| Model | Type | Prose | Code | Chat | Avg | 4 streams | With MLX 0.32.5: avg / 4 streams |
|---|---|---|---|---|---|---|---|
| `qwen3.8:27b-nvfp4` | dense 27B, MTP head | 93.1 | 116.8 | 85.7 | 98.5 | 212 | 101.4 / 208 |
| `qwen3.6:35b-a3b` | MoE 35B, 3B active | 187.9 | 226.9 | 179.6 | 198.1 | 322 | 192.1 / 311 |
| `gemma4:31b` | dense 31B | 79.1 | 96.3 | 65.0 | 80.1 | 188 | 80.3 / 188 |
| `inkling-2-mini:26b-a5b-nvfp4` | looped MoE 26B | 84.6 | 94.8 | 79.1 | 86.2 | 84 | 88.1 / 86 |

- Swapping in MLX 0.32.5 alone moves every model by 3% or less. Its value is
  in combination with other patches (see the Qwen3.8 rows above).
- Inkling 2 Mini gains nothing from 4 parallel requests (84 vs 86 for one).
  Its looped layers very possibly keep the MLX runner from batching it.
- Inkling's thinking cannot be fully turned off in Ollama 0.40.18, so its
  tok/s here include hidden reasoning tokens.

## What we learned so far

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/bandwidth-dark.svg">
  <img alt="Bars: peak memory bandwidth 1,150 GB/s, matmuls of one step 1,006 GB/s, whole plain decode step 757 GB/s." src="charts/bandwidth-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/rows-dark.svg">
  <img alt="Lines: ms per decode step against rows per matmul. nvfp4 rises from 14 ms at one row to 38 ms at five rows; affine 4-bit drops to 16 ms from four rows." src="charts/rows-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/parallel-dark.svg">
  <img alt="Lines: total tok/s at 1, 2 and 4 parallel requests. The best single-stream build leads at 1 and 2, the official build leads at 4 (195 against 171)." src="charts/parallel-light.svg" width="760">
</picture>



- Patches interact. The same padding patch is +4.6% on the MLX that Ollama
  0.40.18 ships and −5.6% on code with MLX 0.32.5. Fusion flips sign too. So
  every patch is judged inside the stack it ships in.
- The format that wins depends on the text: nvfp4 is faster on prose and chat,
  int4 on code, where MTP drafts deeper and cheap 4-row verifies pay off.
- The best stack depends on the mode: DFlash2 wins one or two streams, the
  official MTP build wins four parallel streams.
- Qwen 4 (MoE with 4 hyper-connection streams): ARA removes most refusals, but a classic
  output projection does not, at any rank up to 16 or per stream. Its official build is
  already the fastest we can make: MTP gives +70%, and uniform 4-bit rebuilds are slower.
- Measure speed with no other GPU load. A background load cut Qwen 4's measured decode
  from ~130 to 44–54 tok/s in one screen.
- Best so far: +29% (128.6 tok/s on prod, 117 on the test server) against 100, from uniform int4 with a DFlash2 draft. The +50% goal needs more
  accepted tokens per weight pass, not only kernels.

## Patches (`patches/ollama`)

Each patch is off unless its environment variable is set. 0001–0006 were
written against v0.40.18 (branch `atlas-dev`); production runs them on
upstream main with PRs #19745 and #19769 (branch `atlas-next2`), plus 0007
and 0008.

1. `OLLAMA_MLX_SPECULATIVE=0`: turn draft heads off, to measure them.
2. `OLLAMA_QUANTIZE_UNIFORM=1` (create), `OLLAMA_MLX_PAD_ROWS=1` and
   `OLLAMA_MLX_FUSE=1` (runner).
3. Runner knobs: `OLLAMA_MLX_MAX_ACTIVE_GB` (memory cap per runner),
   `OLLAMA_MLX_PREFILL_CHUNK`, `OLLAMA_MLX_SNAPSHOT_GB`, `OLLAMA_MLX_DRAFT_MAX_ACTIVE`.
4. `OLLAMA_MLX_DRAFT_VOCAB` and `OLLAMA_MLX_DRAFT_VOCAB_FILE` (small draft head,
   token list from `bench/token_rank.py`), `OLLAMA_MLX_PROFILE=1` (time per block,
   research only), `OLLAMA_MLX_PROBE_MAX` (depth probe backoff cap).
5. `OLLAMA_MLX_PAD_ROWS=3` (pad only 3 rows), `OLLAMA_MLX_ALT_STATS=1` (draft
   second-choice counts, research only).
6. **`OLLAMA_MLX_TURN_SNAPSHOTS=1`**: save state at the start of the last chat
   turns. In production.
7. **`OLLAMA_KV_CACHE_WRITE_DELAY`** (for PR #19745): write a conversation to
   the disk cache once it is idle, not after every turn. In production (10m).
8. **`no_cache_persist`** request option: keep a request out of the disk
   cache. Open WebUI's Temporary Chats send it. In production.
9. **`OLLAMA_REQUEST_METRICS=1`**: one numbers-only log line per chat request
   (tokens, times, client, tier, temporary or not). In production.
10. **`OLLAMA_PRIORITY=1`** + `OLLAMA_PRIORITY_KEY_FILE`: priority tiers. In production.

Built Go-only on the Mac (`go build`), with the MLX libraries of the shipped
Ollama next to the binary. No Xcode needed. To try MLX 0.32.5, copy
`libmlx.dylib` and `mlx.metallib` from the `mlx` PyPI wheel into
`mlx_metal_v4/` next to the binary.

## Upstream leads

Drafts of the issues we plan to file are in `upstream/`.


- MLX: no fast fp4 kernel for 2–5 rows on NAX GPUs (`use_qmv_mma` min_rows 6);
  affine has one from 4 rows (#4787, #4827). A fp port for 2–5 rows would
  speed up MTP verification and batched decode.
- Ollama: follow-ups re-read up to 8k tokens because the prefix cache saves
  recurrent state only every 8192 tokens (fixed by patch 0006; issue draft in
  `upstream/`). No KV quantization on MLX. No request priority: filed as
  [ollama/ollama#20006](https://github.com/ollama/ollama/issues/20006) (2026-11-29).
- Ollama open PRs we tested: #19769 (batched DFlash2 drafts, +58% at 8
  clients) and #19745 (disk cache; 2.2 GB written per turn unless writes wait
  for idle, our patch 0007). Both run in production here. #18358 is not
  needed for Qwen3.8.

## Charts

`charts/make_charts.py` draws every chart, light and dark, from the numbers in
the results log.

## License

MIT, as Ollama. See `LICENSE`.
