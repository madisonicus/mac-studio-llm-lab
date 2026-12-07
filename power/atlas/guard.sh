#!/bin/bash
# Memory and disk guard for lab jobs (runs as root): if swap passes 4 GiB (8 GiB until 2026-12-05; owner rule: abort on swap > 4 GB), free memory drops under 12%,
# or free disk drops under 20 GiB (Ben, 2026-11-30: no system lock from a full disk),
# or the model processes (see lab_mem) pass 80 GiB, or free + purgeable + file-backed memory drops under 8 GiB,
# stop every lab.heretic.* job and unload test models, so production and chats keep working.
# 2026-12-04: the 12-03 19:45 panic was memory exhaustion (test runner 72.35 GiB + main runner 18.22 GiB,
# 14 MB free, watchdogd starved). memory_pressure's free percentage counts inactive pages, so it missed it.
# Runner RSS is not added to wired memory: MLX wires its Metal buffers, so the sum counted them twice
# (false stop 2026-12-04 13:00: 42 + 47 GiB with 48% free).
L=/Users/Shared/lab-arms/guard.log
# 2026-12-05: the 80 GiB budget counts every model process: Ollama runners (both servers, MLX engine),
# llama-server runners (the llama.cpp engine of ollama-next3; the old rule missed them), and the heretic
# user's Python processes (MLX lab jobs). Per process it takes the larger of RSS and the physical footprint
# (top MEM). Measured 2026-12-05: mlx_lm.convert of Qwen 4 peaked at 15.1 GB RSS but 60.4 GB footprint;
# a llama-server runner had 655 MB RSS (clean mmap pages) but 94 MB footprint. Not added to wired memory.
# 2026-12-06: also a Metal inference engine run as user heretic (process name strata).
# Its arena is wired; pages it reads from files are file-backed.
lab_mem() {
  local pids args p
  pids=$(ps -axo pid=,user=,rss=,command= | awk '!/awk/ && (($2=="heretic" && $4 ~ /python/) || /ollama runner/ || /llama-server/ || ($2=="heretic" && $4 ~ /build-metal\/strata/)) {print $1":"$3}')
  [ -z "$pids" ] && { echo 0; return; }
  args=""; for p in $pids; do args="$args -pid ${p%%:*}"; done
  { echo "$pids" | tr ' ' '\n' | awk -F: '{print "rss", $1, $2}'
    top -l 1 -stats pid,mem $args | awk 'NR>12 && $1 ~ /^[0-9]+$/ {v=$2; gsub(/[+-]$/,"",v); u=substr(v,length(v)); n=v+0
      k = (u=="G") ? n*1048576 : (u=="M") ? n*1024 : (u=="K") ? n : (u=="B") ? n/1024 : n; print "fp", $1, int(k)}'
  } | awk '{ if ($3 > m[$2]) m[$2] = $3 } END { for (p in m) s += m[p]; print int(s/1048576) }'
}
measure() {
  free=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  sw=$(sysctl -n vm.swapusage | grep -oE 'used = [0-9]+' | grep -oE '[0-9]+')
  disk=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
  run=$(lab_mem)
  avail=$(vm_stat | awk '/page size of/{ps=$8} /Pages free|Pages purgeable|File-backed pages/{gsub("\\.","",$NF); s+=$NF} END{print int(s*ps/2^30)}')
}
# 2026-12-07: "guard.sh status" started a second guard loop as root (every argument ran the loop).
# Now "status" only reads and prints, any other argument is an error, and a second loop refuses to start.
case "${1:-}" in
  status)
    measure
    echo "free=${free}% (stop <12) swap=${sw}M (stop >4096) disk=${disk}G (stop <20) models=${run}G (stop >80) avail=${avail}G (stop <8)"
    grep STOP "$L" 2>/dev/null | tail -1 | sed 's/^/last stop: /'
    exit 0 ;;
  "") ;;
  *) echo "usage: guard.sh [status]   (no argument: the guard loop, run by launchd lab.guard)" >&2; exit 2 ;;
esac
# 2026-12-07 review: the pidfile check could refuse forever when a dead guard's pid was reused by another
# process (kill -0 succeeds), and it wrote nothing anyone reads. Now a kernel lock (lockf), released when the
# loop dies, and every refusal goes to the guard log. The outer process holds the lock; the loop runs inside it.
if [ -z "${GUARD_LOCKED:-}" ]; then
  GUARD_LOCKED=1 /usr/bin/lockf -s -t 0 /var/run/lab-guard.lock /bin/bash "$0"; rc=$?
  [ "$rc" = 75 ] && echo "$(date -u +%FT%TZ) REFUSED: another guard loop holds /var/run/lab-guard.lock" >> "$L"
  exit "$rc"
fi
echo $$ > /var/run/lab-guard.pid   # information only: the pid of the loop
# 2026-12-07 review: after a STOP the loop slept 300 s and measured nothing, so a second breach in that
# time (a new load, a restarted engine) went unseen. Now the 300 s after a STOP are a cooldown: the loop
# measures every 10 s and logs each value (COOLDOWN lines). A breach in the cooldown stops again if there
# is something to stop. If nothing is left, it logs a BREACH line and does not repeat the floor ramp.
COOL=300
stoppable() {   # what a stop acts on now; empty output: nothing to stop
  launchctl list | awk '/lab\.(heretic|queue)/{print $3}' | grep -v -e keepwarm -e flatload -e floor
  pgrep -u heretic -x strata
  for p in $(pgrep -u heretic python); do ps -o command= -p "$p" | grep -q -e keepwarm -e flatload -e strata/terminal/serve/server.py || echo "$p"; done
  curl -s -m 5 127.0.0.1:11500/api/ps | grep -oE '"name":"[^"]+"' | head -1
}
cool_until=0
while true; do
  measure
  vals="free=${free}% swap=${sw}M disk=${disk}G models=${run}G avail=${avail}G"
  if { [ -n "$free" ] && [ "$free" -lt 12 ]; } || { [ -n "$sw" ] && [ "$sw" -gt 4096 ]; } || { [ -n "$disk" ] && [ "$disk" -lt 20 ]; } || [ "$run" -gt 80 ] || { [ -n "$avail" ] && [ "$avail" -lt 8 ]; }; then
    if [ "$(date +%s)" -lt "$cool_until" ] && [ -z "$(stoppable)" ]; then
      echo "$(date -u +%FT%TZ) BREACH in cooldown, nothing left to stop: $vals" >> $L
      sleep 10; continue
    fi
    # Gentle stop: raise the floor to cover the job's draw, stop the job, then lower the floor slowly.
    echo 0.95 > /Users/heretic/runs/floor.target; echo 0.9 > /Users/heretic/runs/floor2.target
    { [ "$run" -gt 80 ] || [ "$avail" -lt 8 ]; } && sleep 5 || sleep 25   # memory near the limit: stop first
    # lab.queue* jobs too (2026-12-03: the guard fired at 62 GB swap with no job to stop). The jobs set
    # AbandonProcessGroup, so a bootout leaves the Python child running: stop the heretic user's
    # Python processes too, except the floors and the Flash-Next server (it holds no model: its engine is
    # strata, stopped above; 2026-12-07), and unload the test server's model.
    jobs=$(launchctl list | awk '/lab\.(heretic|queue)/{print $3}' | grep -v -e keepwarm -e flatload -e floor)
    for j in $jobs; do launchctl bootout system/$j 2>/dev/null; done
    for p in $(pgrep -u heretic -x strata); do kill "$p" 2>/dev/null; done   # the Strata engine (not python)
    for p in $(pgrep -u heretic python); do
      ps -o command= -p "$p" | grep -q -e keepwarm -e flatload -e strata/terminal/serve/server.py || kill "$p" 2>/dev/null
    done
    m=$(curl -s -m 5 127.0.0.1:11500/api/ps | grep -oE '"name":"[^"]+"' | head -1 | cut -d'"' -f4)
    [ -n "$m" ] && curl -s -m 10 127.0.0.1:11500/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null
    echo 0.9 > /Users/heretic/runs/floor.target; echo 0 > /Users/heretic/runs/floor2.target; sleep 25
    touch /Users/heretic/runs/floor2.stop /Users/heretic/runs/floor.stop /Users/heretic/runs/keepwarm.stop /Users/heretic/runs/flatload.stop
    echo "$(date -u +%FT%TZ) STOP $vals jobs: $jobs" >> $L
    cool_until=$(( $(date +%s) + COOL ))
  elif [ "$(date +%s)" -lt "$cool_until" ]; then
    echo "$(date -u +%FT%TZ) COOLDOWN $vals" >> $L
  fi
  sleep 10
done
