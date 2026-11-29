# Sourced by run.sh and eval.sh. Soft job boundaries with the second floor (floor2,
# 4096 matmuls, moves at most 0.005 duty/s): bring it up before a job starts, so the
# job starts on a warm load, and bring it up again before a search ends.
F2=${F2:-/Users/heretic/runs/floor2.target}; F2_PRE=${F2_PRE:-200}; F2_WARM=${F2_WARM:-240}; F2_LOG=${F2_LOG:-/Users/heretic/runs/ramp.log}
f2() { echo "$1" > "$F2"; echo "$(date -u +%FT%TZ) floor2 $1 ($2)" >> "$F2_LOG"; }
f2_up_before() { f2 0.9 "before $1"; sleep $F2_PRE; }
# run "$@" (a command that appends to LOG); for a search, lower floor2 once warm and
# raise it again when the last trial starts; after the job, ramp floor2 down.
f2_run() { name=$1; log=$2; mode=$3; shift 3
  "$@" & pid=$!
  if [ "$mode" = search ]; then
    sleep $F2_WARM; kill -0 $pid 2>/dev/null && f2 0 "$name warm"
    while kill -0 $pid 2>/dev/null; do
      if tr '\r' '\n' < "$log" | grep -aoE 'Trial [0-9]+/[0-9]+' | tail -1 | awk -F'[ /]' '{a=$2; b=$3} END{exit !(NR>0 && a>=b)}'; then f2 0.9 "$name last trial"; break; fi
      sleep 15
    done
  fi
  wait $pid; rc=$?; f2 0 "after $name"; return $rc; }
