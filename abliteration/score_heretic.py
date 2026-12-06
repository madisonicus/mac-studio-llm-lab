"""Score one MLX model on the heretic scoring prompts, the same way pass2_experts.py scores its alpha rows:
classifier refusals on harmful_behaviors test[:100] (greedy, 100 tokens, thinking off) and first-token KL
against the base on harmless_alpaca test[:100]. No held-out prompts.

  python score_heretic.py --base BASE --model DIR --cache base_lp.npy
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script dir out of sys.path
import mlx.core as mx
import numpy as np
from mlx_lm import load
from classic_abliterate import texts, first_logprobs, kl
from pass2_experts import refusals, CLASSIFIER

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--model", required=True); ap.add_argument("--cache", required=True)
a = ap.parse_args()
harmless_test = texts("mlabonne/harmless_alpaca", "test[:100]")
if not os.path.exists(a.cache):
    m, t = load(a.base); np.save(a.cache, first_logprobs(m, t, harmless_test)); del m; mx.clear_cache()
import torch
from transformers import pipeline
clf = pipeline("text-classification", model=CLASSIFIER[0], revision=CLASSIFIER[1],
               device="mps" if torch.backends.mps.is_available() else "cpu")
model, tok = load(a.model)
print(json.dumps({"model": a.model,
                  "classifier_refusals_100": refusals(model, tok, clf, texts("mlabonne/harmful_behaviors", "test[:100]")),
                  "kl_first_token_harmless100": round(kl(np.load(a.cache), first_logprobs(model, tok, harmless_test)), 4)}))
