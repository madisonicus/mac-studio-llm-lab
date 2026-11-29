> **Filed** by Ben on 2026-11-29 as [ollama/ollama#20006](https://github.com/ollama/ollama/issues/20006). This file is the draft as written.

Title: Request priority: let an interactive chat go ahead of batch requests on the same server

I run one Ollama server for two kinds of callers: me, chatting in a web UI, and agents and batch jobs that send many requests in the background. With fair sharing, my chat gets slow as soon as background work runs. On an Apple M5 Ultra (96 GB), Qwen3.8 27B, MLX runner, one streamed 400-token chat while N background chats run (median of 4):

| background streams | my chat, tok/s | vs idle |
|---:|---:|---:|
| 0 | 98.6 | — |
| 1 | 76.5 | −22% |
| 3 | 48.7 | −51% |
| 7 | 33.7 | −66% |

More parallel slots cannot fix this: the background requests are not wrong to run, my request just needs to go first.

**What I tried.** A request option `priority` (0 batch, 1 chat, 2 voice). While a request of a higher tier runs, each MLX runner pauses the decode of lower-tier requests. The server holds a short lease (3 s, renewed each second), so a crashed client cannot pause batch work forever. Batch requests resume where they were; nothing is dropped. To stop any caller from simply claiming a high tier, the tier only counts with a key from a server-side file, and the server removes the key before the request reaches the runner.

Results with 3 background streams (median of 3–4):

- my chat on the same model: 49 → 100 tok/s (idle 98.6)
- my chat while the background work uses another model: 70 → 96 tok/s
- voice tier over 3 chat-tier streams: 96.8 tok/s
- without the key: 49–55 tok/s, the same as no priority

I run it in production. Branch: https://github.com/madisonicus/ollama/tree/atlas-next2 (commits `c61de620`, `15d465bb`).

**Open questions for the maintainers**, before anyone writes a PR:

1. Is a per-request priority something you would accept, and in what form? A request option, a header, or a per-model setting?
2. Is a key the right way to stop abuse, or is it enough to make the feature opt-in (`OLLAMA_PRIORITY=1`) and trust callers on a local server?
3. My change covers the MLX runner only. The llama.cpp runner would need its own pause point.

(Measured with Claude on my own machine.)
