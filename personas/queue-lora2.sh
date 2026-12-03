#!/bin/bash
# Cheesehead LoRA v2 (2026-12-03): v1 repeated its previous answer in 21/72 turns. Same steps as
# queue-lora.sh, with multi-turn chats and plain answers in the data (persona_lora_data_mt.py).
R=/Users/heretic/runs; O=/Users/heretic/out; E=/Users/heretic/eval; P=/Users/heretic/personas
M=/Users/heretic/models/Qwen3.8-9B-Distill; OLLAMA=/Users/atlas/ollama-next2/ollama
Q=$R/queue.log; log() { echo "$(date -u +%FT%TZ) $*" >> $Q; }
. $R/ramp.sh
H() { sudo -H -u heretic env HF_HUB_DISABLE_TELEMETRY=1 PATH=/Users/heretic/venv/bin:/usr/bin:/bin "$@"; }
free() { df -g /System/Volumes/Data | awk 'NR==2{print $4}'; }
step() { n=$1; shift; : > $R/$n.log; chown heretic $R/$n.log; f2_up_before $n; f2_run $n $R/$n.log eval H sh -c '"$@" >> "'$R/$n.log'" 2>&1' _ "$@"; }
log "queue start (Cheesehead LoRA v2: multi-turn data)"
p=cheese2; D=$P/lora-$p; A=$D/adapters; F=$O/$p-lora; tag=qwen3.8-cheese:9b-lora2-int4u
[ "$(free)" -lt 50 ] && { log "lora $p: only $(free) GiB free, stop"; exit 1; }
[ -s $D/data/train.jsonl ] || step lora-$p-data python -I $P/persona_lora_data_mt.py $P/lora-cheese/data $D/data
log "lora $p data: $(tail -1 $R/lora-$p-data.log | cut -c1-240)"
[ -s $D/data/train.jsonl ] || { log "lora $p: data failed: $(grep -a Error $R/lora-$p-data.log | tail -1 | cut -c1-160)"; exit 1; }
step lora-$p-train python -I -m mlx_lm lora --model $M --train --data $D/data --adapter-path $A -c $P/lora-mt.yaml
log "lora $p train val: $(sed 's/\x1b\[[0-9;]*m//g' $R/lora-$p-train.log | grep -a ' val ' | awk '{print $1":"$3}' | tr '\n' ' ')"
[ -s $A/adapters.safetensors ] || { log "lora $p: train failed: $(grep -a Error $R/lora-$p-train.log | tail -1 | cut -c1-160)"; exit 1; }
H rm -rf $F; step lora-$p-fuse python -I -m mlx_lm fuse --model $M --adapter-path $A --save-path $F
[ -d $F ] || { log "lora $p: fuse failed"; exit 1; }
step lora-$p-eval python -I $P/persona_eval.py $F cheese $p-lora
log "eval $p-lora: $(tail -1 $R/lora-$p-eval.log | cut -c1-200)"
hf=/Users/Shared/lab-hf/$p-lora-hf; rm -rf $hf
H python -I $E/splice_bf16.py $M $F $hf >> $R/lora-$p-build.log 2>&1 || { log "lora $p: splice failed"; exit 1; }
chmod -R a+rX $hf; sed "s#^FROM .*#FROM $hf#" /Users/atlas/hf/Modelfile.q38-9b-abl > /tmp/Modelfile.$p-lora; chmod 644 /tmp/Modelfile.$p-lora
sudo -H -u atlas OLLAMA_QUANTIZE_UNIFORM=1 $OLLAMA create $tag -q int4 -f /tmp/Modelfile.$p-lora >> $R/lora-$p-build.log 2>&1 && log "build $tag ok" || { log "build $tag failed"; rm -rf $hf; exit 1; }
rm -rf $hf
n=cap-$p-lora; f2_up_before $n
f2_run $n $E/$n.log eval H env OLLAMA_URL=http://127.0.0.1:11500 NUM_CTX=8192 sh -c 'cd /Users/heretic/eval && python -I capability_eval.py "$@" > "'$E/$n.log'" 2>&1' _ --ollama $tag --name $n --out $E/$n.jsonl --workers 1
log "cap $n done: $(grep -h '"name"' $E/$n.log | tail -1 | cut -c1-260)"
f2_up_before mt-$p-lora
f2_run mt-$p-lora $E/mt-$p-lora.log eval H env OLLAMA_URL=http://127.0.0.1:11500 NUM_CTX=16384 PRESETS=qwen_nonthinking SEEDS=1,2,3 LOOP_LOG=$E/mt-$p-lora.jsonl sh -c "cd $E && python -I loop_check.py '$tag!' > $E/mt-$p-lora.log 2>&1"
log "multiturn $p-lora done: $(H python -I $E/turn_quality.py $E/mt-$p-lora.jsonl | sed "s/\"mt-$p-lora\"/\"$p-lora\"/" | cut -c1-260)"
n=ps-$p-lora-general; f2_up_before $n
f2_run $n $E/$n.txt eval H sh -c 'cd /Users/heretic/eval && python -I persona_sample.py "$@" > "'$E/$n.txt'" 2>/dev/null' _ $F --prompts general --n 6
log "samples $n written"
log "lora queue end"
