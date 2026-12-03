#!/bin/bash
# usage: launch.sh <name> <heretic-mlx args...>  -- one-shot launchd job as user heretic
set -e
# Settle after a power return: no lab job in the first 10 minutes after boot (rack inrush + atlas load must not stack).
boot=$(sysctl -n kern.boottime | sed -E 's/.*sec = ([0-9]+).*/\1/'); up=$(( $(date +%s) - boot ))
if [ "$up" -lt 600 ]; then echo "refused: atlas up only $((up/60)) min (need 10)" >&2; exit 4; fi
# Breaker protection: Low Power Mode was required 2026-11-28/29 and lifted by the owner on 2026-11-29. Never toggle it while jobs run.
# Disk precheck: refuse to start with less than MIN_FREE_GIB free (default 100).
free=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
# The floors write nothing to disk, and a refused floor leaves a job start unprotected (2026-11-29), so they are exempt.
case "$1" in floor*|keepwarm|cpu) MIN_FREE_GIB=0 ;; esac
if [ "$free" -lt "${MIN_FREE_GIB:-100}" ]; then echo "refused: only ${free} GiB free (need ${MIN_FREE_GIB:-100})" >&2; exit 3; fi
name=$1; shift
plist="/Library/Application Support/lab-heretic/lab.heretic.$name.plist"
RUNNER="${RUNNER:-}" /usr/bin/python3 - "$plist" "$name" "$@" <<'PY'
import plistlib, sys
import os
RUNNER = os.environ.get("RUNNER") or "/Users/heretic/runs/run.sh"
path, name, args = sys.argv[1], sys.argv[2], sys.argv[3:]
plistlib.dump({"Label": f"lab.heretic.{name}", "UserName": "heretic", "GroupName": "staff",
  "ProgramArguments": [RUNNER, name, *args],
  "WorkingDirectory": "/Users/heretic/runs", "RunAtLoad": True, "KeepAlive": False, "AbandonProcessGroup": True,
  "EnvironmentVariables": {"HOME": "/Users/heretic"},
  "StandardOutPath": "/dev/null", "StandardErrorPath": "/dev/null"}, open(path, "wb"))
PY
/bin/launchctl bootout system/lab.heretic.$name 2>/dev/null || true
/bin/launchctl bootstrap system "$plist"
echo "launched lab.heretic.$name"
