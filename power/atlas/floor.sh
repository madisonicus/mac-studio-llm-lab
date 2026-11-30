#!/bin/bash
# Keep-warm floor that follows runs/floor.target at a limited rate; ramps down over 2 min when runs/floor.stop exists.
rm -f /Users/heretic/runs/floor.stop
exec /Users/heretic/venv/bin/python -I /Users/heretic/eval/keepwarm.py /Users/heretic/runs/floor.stop --target 0.9 --ramp 300 --down 120 --target-file /Users/heretic/runs/floor.target --rate 0.02 >> /Users/heretic/runs/floor.log 2>&1
