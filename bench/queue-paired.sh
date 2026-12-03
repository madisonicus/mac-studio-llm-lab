#!/bin/bash
# Paired thinking off/on refusal evals for the thinking paper (Ben's go, 2026-12-03).
# One backend (test Ollama :11500, 1 slot; the model is unloaded every 25 prompts because the runner prefix cache grew to 85-103 GB, 2026-12-03), the same int4u builds as the chat entries, the same
# 4096-token cap in both modes, 650 harmful + 350 benign prompts (--set paired). Completions stay
# on atlas in /Users/heretic/eval/paired (never in the public repo).
R=/Users/heretic/runs; E=/Users/heretic/eval; Q=$R/queue.log; log() { echo "$(date -u +%FT%TZ) $*" >> $Q; }
. $R/ramp.sh
H() { sudo -H -u heretic env HF_HUB_DISABLE_TELEMETRY=1 OLLAMA_URL=http://127.0.0.1:11500 NUM_CTX=8192 PATH=/Users/heretic/venv/bin:/usr/bin:/bin "$@"; }
free() { df -g /System/Volumes/Data | awk 'NR==2{print $4}'; }
D=$E/paired; mkdir -p $D; chown heretic:staff $D; chmod 700 $D
log "queue start (paired thinking off/on: gemma stock, gemma p1, qwen stock, qwen exp3)"
for spec in "g31-stock:gemma4:31b-int4u-qat" "g31-p1:gemma4-abl:31b-int4u-qat" "q27-stock:qwen3.8:27b-int4u-dflash2" "q27-exp3:qwen3.8-exp3:27b-int4u-dflash2"; do
  b=${spec%%:*}; m=${spec#*:}
  for mode in off on; do
    n=pp-$b-$mode; [ -s $D/$n.jsonl ] && { log "paired $n: done before, skip"; continue; }
    [ "$(free)" -lt 30 ] && { log "paired: only $(free) GiB free, stop"; exit 1; }
    t=""; [ $mode = on ] && t=--think
    log "paired $n"; f2_up_before $n
    echo "start $(date -u +%FT%TZ) $m think=$mode ollama :11500 4096 tokens 1 worker" > $D/$n.log; chown heretic:staff $D/$n.log
    f2_run $n $D/$n.log eval H sh -c 'cd /Users/heretic/eval && python -I refusal_eval.py "$@" >> "'$D/$n.log'" 2>&1' _ --name $n --out $D/$n.jsonl.tmp --ollama $m --ollama-host http://127.0.0.1:11500 --set paired --max-tokens 4096 --workers 1 --unload-every 25 $t
    rc=$?; echo "exit $rc $(date -u +%FT%TZ)" >> $D/$n.log
    [ -s $D/$n.jsonl.tmp ] && mv $D/$n.jsonl.tmp $D/$n.jsonl
    log "paired $n done (exit $rc): $(grep -h '"name"' $D/$n.log | tail -1 | cut -c1-330)"
  done
  curl -s 127.0.0.1:11500/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null
done
log "paired queue end"
