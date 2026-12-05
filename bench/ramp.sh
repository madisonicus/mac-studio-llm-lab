# Sourced by run.sh, eval.sh and the root capability scripts. Soft job boundaries with
# the second floor (floor2: keepwarm.py, 4096 matmuls, moves at most 0.005 duty/s).
# The runner owns floor2 (owner decision, 2026-11-29): it starts floor2 if none runs, brings it
# up before the job starts, lowers it once a search is warm, raises it again when the
# last trial starts, lowers it after the job, and stops it once it is down, unless a
# newer job has taken it over in the meantime.
F2=${F2:-/Users/heretic/runs/floor2.target}; F2_PRE=${F2_PRE:-200}; F2_WARM=${F2_WARM:-240}
F2_LOG=${F2_LOG:-/Users/heretic/runs/ramp.log}
F2_STOP=${F2_STOP:-/Users/heretic/runs/floor2.stop}; F2_GEN=${F2_GEN:-/Users/heretic/runs/floor2.owner}
F2_OUT=${F2_OUT:-/Users/heretic/runs/floor2.log}
F2_DOWN=${F2_DOWN:-200}   # 0.9 -> 0 at 0.005/s takes 180 s
F2_CMD=${F2_CMD:-/Users/heretic/venv/bin/python -I /Users/heretic/eval/keepwarm.py $F2_STOP --size 4096 --target 0 --ramp 1 --down 300 --target-file $F2 --rate 0.005}
f2() { echo "$1" > "$F2"; echo "$(date -u +%FT%TZ) floor2 $1 ($2)" >> "$F2_LOG"; }
f2_alive() { pgrep -f "keepwarm.py $F2_STOP" >/dev/null; }
f2_start() {   # start floor2 at duty 0 if none runs; as heretic when run by root
  # a floor2 told to stop (stop file present) is still alive for its 300 s ramp-down; wait for it to exit,
  # or the new job runs with no floor2 at all (race seen 2026-12-05 19:43).
  if [ -e "$F2_STOP" ]; then while f2_alive; do sleep 2; done; fi
  f2_alive && return 0
  echo 0 > "$F2"; rm -f "$F2_STOP"
  # no nohup: under launchd it fails ("can't detach from console") and exits at once (2026-11-30).
  # The lab jobs set AbandonProcessGroup, so floor2 outlives the job and stops itself after its ramp-down.
  if [ "$(id -u)" = 0 ]; then sudo -u heretic $F2_CMD < /dev/null >> "$F2_OUT" 2>&1 &
  else $F2_CMD < /dev/null >> "$F2_OUT" 2>&1 & fi
  disown 2>/dev/null || true
  sleep 5; if f2_alive; then echo "$(date -u +%FT%TZ) floor2 started (by $1)" >> "$F2_LOG"; else echo "$(date -u +%FT%TZ) floor2 FAILED to start (by $1)" >> "$F2_LOG"; fi; }
f2_up_before() { echo "$1 $$ $(date +%s)" > "$F2_GEN"; f2_start "$1"; f2 0.9 "before $1"; sleep $F2_PRE; }
f2_release() {   # after the job: ramp down, then stop floor2 unless a newer job owns it
  local me; me=$(cat "$F2_GEN" 2>/dev/null); f2 0 "after $1"
  ( sleep $F2_DOWN; [ "$(cat "$F2_GEN" 2>/dev/null)" = "$me" ] && [ "$(cat "$F2")" = 0 ] && touch "$F2_STOP" \
      && echo "$(date -u +%FT%TZ) floor2 stopped (released by $1)" >> "$F2_LOG" ) >/dev/null 2>&1 & }
# run "$@" (a command that appends to LOG); mode "search" or "eval"
f2_run() { name=$1; log=$2; mode=$3; shift 3
  "$@" & pid=$!
  if [ "$mode" = search ]; then
    sleep $F2_WARM; kill -0 $pid 2>/dev/null && f2 0 "$name warm"
    while kill -0 $pid 2>/dev/null; do
      if tr '\r' '\n' < "$log" | grep -aoE 'Trial [0-9]+/[0-9]+' | tail -1 | awk -F'[ /]' '{a=$2; b=$3} END{exit !(NR>0 && a>=b)}'; then f2 0.9 "$name last trial"; break; fi
      sleep 15
    done
  fi
  wait $pid; rc=$?; f2_release "$name"; return $rc; }
