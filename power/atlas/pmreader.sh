#!/bin/bash
# Per-second atlas power for the lab (root). Rotates the file each hour so it stays small.
D=/Users/Shared/lab-arms
while true; do
  f=$D/pm-$(date +%Y%m%d-%H).raw
  install -m 644 /dev/null "$f"; ln -sf "$f" $D/pm-current.raw
  powermetrics -i 1000 -n 3600 --samplers cpu_power,gpu_power -o "$f" >/dev/null 2>&1
  chmod 644 "$f"; ln -sf "$f" $D/pm-current.raw
  find $D -name 'pm-*.raw' -mtime +2 -delete
done
