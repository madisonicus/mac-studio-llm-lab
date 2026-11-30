#!/bin/bash
rm -f /Users/heretic/runs/floor2.stop
exec /Users/heretic/venv/bin/python -I /Users/heretic/eval/keepwarm.py /Users/heretic/runs/floor2.stop --size 4096 --target 0 --ramp 1 --down 300 --target-file /Users/heretic/runs/floor2.target --rate 0.005 >> /Users/heretic/runs/floor2.log 2>&1
