#!/bin/bash
# Memory and disk guard for lab jobs (runs as root): if swap passes 8 GiB, free memory drops under 12%,
# or free disk drops under 20 GiB (owner, 2026-11-30: no system lock from a full disk),
# stop every lab.heretic.* job and unload test models, so production and chats keep working.
L=/Users/Shared/lab-arms/guard.log
while true; do
  free=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  sw=$(sysctl -n vm.swapusage | grep -oE 'used = [0-9]+' | grep -oE '[0-9]+')
  disk=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
  if { [ -n "$free" ] && [ "$free" -lt 12 ]; } || { [ -n "$sw" ] && [ "$sw" -gt 8192 ]; } || { [ -n "$disk" ] && [ "$disk" -lt 20 ]; }; then
    # Gentle stop: raise the floor to cover the job's draw, stop the job, then lower the floor slowly.
    echo 0.95 > /Users/heretic/runs/floor.target; echo 0.9 > /Users/heretic/runs/floor2.target; sleep 25
    # lab.queue* jobs too (2026-12-03: the guard fired at 62 GB swap with no job to stop). The jobs set
    # AbandonProcessGroup, so a bootout leaves the Python child running: stop the heretic user's
    # Python processes too, except the floors, and unload the test server's model.
    jobs=$(launchctl list | awk '/lab\.(heretic|queue)/{print $3}' | grep -v -e keepwarm -e flatload -e floor)
    for j in $jobs; do launchctl bootout system/$j 2>/dev/null; done
    for p in $(pgrep -u heretic python); do
      ps -o command= -p "$p" | grep -q -e keepwarm -e flatload || kill "$p" 2>/dev/null
    done
    m=$(curl -s -m 5 127.0.0.1:11500/api/ps | grep -oE '"name":"[^"]+"' | head -1 | cut -d'"' -f4)
    [ -n "$m" ] && curl -s -m 10 127.0.0.1:11500/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null
    echo 0.9 > /Users/heretic/runs/floor.target; echo 0 > /Users/heretic/runs/floor2.target; sleep 25
    touch /Users/heretic/runs/floor2.stop /Users/heretic/runs/floor.stop /Users/heretic/runs/keepwarm.stop /Users/heretic/runs/flatload.stop
    echo "$(date -u +%FT%TZ) STOP free=${free}% swap=${sw}M disk=${disk}G jobs: $jobs" >> $L
    sleep 300
  fi
  sleep 30
done
