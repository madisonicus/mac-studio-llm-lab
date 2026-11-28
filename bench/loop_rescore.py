"""Strict loop score for loop_check*.py logs: an answer is degenerate when it hits
the 1500-token cap AND a 25-character span repeats 4+ times in its last 900
characters.  python loop_rescore.py LOG.jsonl [...]"""
import json,sys,glob,os
def degenerate(t, tokens, cap):
    if tokens < cap - 5: return False
    tail = t[-900:]
    # a cycle: some 25-char span occurs >=4 times in the last 900 chars
    for i in range(0, len(tail) - 25, 5):
        if tail.count(tail[i:i+25]) >= 4: return True
    return False
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]
    cap = 1500
    d=[r for r in R if degenerate(r['text'], r['tokens'], cap)]
    print(f"{os.path.basename(f):38s} turns={len(R):3d} degenerate={len(d):2d} old_flag={sum(1 for r in R if r.get('loop'))}")
