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
    jobs=$(launchctl list | awk '/lab\.heretic\./{print $3}' | grep -v -e keepwarm -e flatload -e floor)
    for j in $jobs; do launchctl bootout system/$j 2>/dev/null; done
    echo 0.9 > /Users/heretic/runs/floor.target; echo 0 > /Users/heretic/runs/floor2.target; sleep 25
    touch /Users/heretic/runs/floor2.stop /Users/heretic/runs/floor.stop /Users/heretic/runs/keepwarm.stop /Users/heretic/runs/flatload.stop
    echo "$(date -u +%FT%TZ) STOP free=${free}% swap=${sw}M disk=${disk}G jobs: $jobs" >> $L
    sleep 300
  fi
  sleep 30
done
