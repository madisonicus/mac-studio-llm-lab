#!/usr/bin/env python3
"""GPQA leak check for this public repo (CI). GPQA's questions, choices, explanations and model outputs on them
must never be published here: results are aggregate scores only. GPQA's authors ask that the questions are not
reposted.

hashes.txt holds salted SHA-256 hashes (16 hex digits) of every 8-word shingle of GPQA (extended set). The salt is
the repo secret GPQA_GATE_SALT, so the list cannot be checked against guessed text without it. Every tracked text
file is checked; one match fails the job. Same rules as the owner's pre-push hook.

Canary (not GPQA; it shows that CI fails on a match): the list also holds the hash of the shingle
"quokka lantern ferments violet tundra over seventeen marimbas". A test branch with that sentence must fail.
"""
import hashlib, os, re, subprocess, sys

N = 8
COMMON = set("a an the of to in on at by for and or is are was be that this it with as from which what".split())


def counts(s):
    return not all(w in COMMON for w in s) and sum(1 for w in s if re.fullmatch(r"[a-z]{3,}", w)) >= 4


salt = os.environ.get("GPQA_GATE_SALT", "").strip().encode()
if len(salt) < 16:
    sys.exit("GPQA_GATE_SALT is not set: the check cannot run (fail closed)")
here = os.path.dirname(os.path.abspath(__file__))
hs = set(open(os.path.join(here, "hashes.txt")).read().split())
files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True).stdout.split("\0")
bad = 0
for f in files:
    if not f or f.startswith(".github/gpqa-gate/"):
        continue
    try:
        raw = open(f, "rb").read()
    except OSError:
        continue
    if b"\0" in raw[:8192]:
        continue                                    # binary
    ws = re.findall(r"[a-z0-9]+", raw.decode("utf-8", "replace").lower())
    n = sum(1 for i in range(len(ws) - N + 1)
            if counts(ws[i:i + N]) and hashlib.sha256(salt + b"\0" + " ".join(ws[i:i + N]).encode()).hexdigest()[:16] in hs)
    if n:
        bad += 1
        print(f"::error file={f}::{n} 8-word shingles match GPQA text; publish aggregate scores only")
print(f"checked {len(files)} files, {bad} with GPQA text")
sys.exit(1 if bad else 0)
