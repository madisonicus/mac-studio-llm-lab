#!/bin/bash
# Memory guard for lab jobs (runs as root): if swap passes 8 GiB or free memory drops under 12%,
# stop every lab.heretic.* job and unload test models, so production and chats keep working.
L=/Users/Shared/lab-arms/guard.log
while true; do
  free=$(memory_pressure | awk '/free percentage/{gsub("%","",$5);print $5}')
  sw=$(sysctl -n vm.swapusage | grep -oE 'used = [0-9]+' | grep -oE '[0-9]+')
  if { [ -n "$free" ] && [ "$free" -lt 12 ]; } || { [ -n "$sw" ] && [ "$sw" -gt 8192 ]; }; then
    # Gentle stop: raise the floor to cover the job's draw, stop the job, then lower the floor slowly.
    echo 0.95 > /Users/heretic/runs/floor.target; echo 0.9 > /Users/heretic/runs/floor2.target; sleep 25
    jobs=$(launchctl list | awk '/lab\.heretic\./{print $3}' | grep -v -e keepwarm -e flatload -e floor)
    for j in $jobs; do launchctl bootout system/$j 2>/dev/null; done
    echo 0.9 > /Users/heretic/runs/floor.target; echo 0 > /Users/heretic/runs/floor2.target; sleep 25
    touch /Users/heretic/runs/floor2.stop /Users/heretic/runs/floor.stop /Users/heretic/runs/keepwarm.stop /Users/heretic/runs/flatload.stop
    echo "$(date -u +%FT%TZ) STOP free=${free}% swap=${sw}M jobs: $jobs" >> $L
    sleep 300
  fi
  sleep 30
done
