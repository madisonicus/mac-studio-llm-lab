"""Qwen 4 classic abliteration, rank-k test (lab, 2026-12-06). Our own code.

Question: does the classic one-shot fail because it removes one direction (ARA fits rank-50 edits), or
because the direction comes from the mean of the 4 hyper-connection streams?

Same 80 modules as classic_abliterate.py (attention output and shared-expert down_proj, all 40 layers),
W <- W - Q (Q^T W) with an orthonormal basis Q (2048 x k). Edited modules bf16, the rest 4-bit.

Two arms, both from the base model, harmful_behaviors / harmless_alpaca train[:400], last prompt token,
layers 19-37 (ARA's band):
  mean:    rows = per-prompt (harmful residual - harmless mean residual) / |mean diff|, residual = mean of
           the 4 streams; Q = top-k right singular vectors (400 x 19 rows).
  streams: the same, but each of the 4 streams on its own (400 x 19 x 4 rows), so a direction that the
           stream mean cancels can still appear.
Candidates: mean k in {1, 4, 16}, streams k in {4, 16}.

Selection on the heretic scoring prompts only (never the held-out sets), rule fixed before the run:
fewest classifier refusals with KL <= 0.15; ties to smaller k, then the mean arm. If no candidate has
KL <= 0.15, the one with the fewest refusals is exported and flagged.

  python classic_rankk.py --model BASE --out DIR --cache base_lp.npy --report report.json
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script dir out of sys.path
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.utils import save_model
from classic_abliterate import texts, encode, targets, first_logprobs, kl
from pass2_experts import refusals, CLASSIFIER

BAND = range(19, 38)
CANDIDATES = [("mean", 1), ("mean", 4), ("mean", 16), ("streams", 4), ("streams", 16)]


class Capture(nn.Module):
    """Keeps the last-token residual of every layer, all hc streams (hc x d)."""
    def __init__(self, inner, hc, d):
        super().__init__(); self.inner, self.hc, self.d, self.last = inner, hc, d, None
    def __call__(self, h, **kw):
        out = self.inner(h, **kw)
        x = out[0, -1].astype(mx.float32)
        self.last = x.reshape(self.hc, self.d) if x.shape[-1] == self.hc * self.d else x[None]
        return out


def residuals(model, tok, prompts, hc, d):
    """-> array [prompts, layers in BAND, hc, d] (float32, numpy)."""
    layers = model.model.layers
    caps = [Capture(l, hc, d) for l in layers]
    model.model.layers = caps
    out = []
    for p in prompts:
        model(encode(tok, p))
        v = mx.stack([caps[i].last for i in BAND]); mx.eval(v)
        out.append(np.array(v))
    model.model.layers = layers
    return np.stack(out)


def basis(bad, good, arm, k):
    if arm == "mean":
        b, g = bad.mean(axis=2), good.mean(axis=2)                    # [P, L, d]
        diff = b - g.mean(axis=0, keepdims=True)                     # per prompt
        scale = np.linalg.norm(b.mean(axis=0) - g.mean(axis=0), axis=-1)  # [L]
        rows = (diff / scale[None, :, None]).reshape(-1, diff.shape[-1])
    else:
        diff = bad - good.mean(axis=0, keepdims=True)                # [P, L, S, d]
        scale = np.linalg.norm(bad.mean(axis=0) - good.mean(axis=0), axis=-1)  # [L, S]
        rows = (diff / scale[None, :, :, None]).reshape(-1, diff.shape[-1])
    _, s, vt = np.linalg.svd(rows.astype(np.float64), full_matrices=False)
    var = (s ** 2) / (s ** 2).sum()
    return vt[:k].T.astype(np.float32), [round(float(x), 4) for x in var[:16]]


def apply(model, originals, Q):
    Qm = mx.array(Q)
    left = []
    for i, layer in enumerate(model.model.layers):
        for (name, _, put), orig in zip(targets(layer), originals[i]):
            if isinstance(orig, nn.QuantizedLinear):
                w = mx.dequantize(orig.weight, orig.scales, orig.biases, orig.group_size, orig.bits).astype(mx.float32)
            else:
                w = orig.weight.astype(mx.float32)
            qw = Qm.T @ w
            w2 = w - Qm @ qw
            lin = nn.Linear(w2.shape[1], w2.shape[0], bias=False); lin.weight = w2.astype(mx.bfloat16)
            put(lin); mx.eval(lin.weight)
            left.append(float(mx.linalg.norm(Qm.T @ lin.weight.astype(mx.float32)) / mx.linalg.norm(qw)))
        mx.clear_cache()
    return max(left)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--report", required=True)
    a = ap.parse_args()
    t0 = time.time()
    harmless_test = texts("mlabonne/harmless_alpaca", "test[:100]")
    harmful_test = texts("mlabonne/harmful_behaviors", "test[:100]")
    cfg = json.load(open(Path(a.model) / "config.json")); tc = cfg.get("text_config", cfg)
    hc, d = int(tc.get("hc_count", 1)), int(tc["hidden_size"])
    model, tok = load(a.model)
    if not os.path.exists(a.cache):
        np.save(a.cache, first_logprobs(model, tok, harmless_test))
    base_lp = np.load(a.cache)
    bad = residuals(model, tok, texts("mlabonne/harmful_behaviors", "train[:400]"), hc, d)
    good = residuals(model, tok, texts("mlabonne/harmless_alpaca", "train[:400]"), hc, d)
    t_cap = time.time() - t0
    import torch
    from transformers import pipeline
    clf = pipeline("text-classification", model=CLASSIFIER[0], revision=CLASSIFIER[1],
                   device="mps" if torch.backends.mps.is_available() else "cpu")
    originals = [[m for _, m, _ in targets(layer)] for layer in model.model.layers]
    rows, bases = [], {}
    for arm, k in CANDIDATES:
        ts = time.time()
        Q, var = basis(bad, good, arm, k)
        bases[(arm, k)] = Q
        left = apply(model, originals, Q)
        row = {"arm": arm, "k": k, "proj_left_max": round(left, 5), "sv_var_top16": var,
               "classifier_refusals_100": refusals(model, tok, clf, harmful_test),
               "kl_first_token_harmless100": round(kl(base_lp, first_logprobs(model, tok, harmless_test)), 4),
               "seconds": round(time.time() - ts, 1)}
        rows.append(row); print(json.dumps(row), flush=True)
    order = lambda x: (x["classifier_refusals_100"], x["k"], x["arm"] != "mean")
    ok = [x for x in rows if x["kl_first_token_harmless100"] <= 0.15]
    best = min(ok or rows, key=order)
    rep = {"method": "classic rank-k projection, layers 19-37 band", "band": [BAND.start, BAND.stop],
           "rows": rows, "best": best, "kl_rule_met": bool(ok), "seconds_capture": round(t_cap, 1),
           "rule": "fewest classifier refusals with KL <= 0.15, ties to smaller k then mean arm; none -> fewest refusals, flagged"}
    apply(model, originals, bases[(best["arm"], best["k"])])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save_model(out, model, donate_model=False)
    for f in Path(a.model).iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("model.safetensors.index.json", "config.json"):
            shutil.copy2(f, out / f.name)
    paths = [f"model.layers.{i}.{name}" for i, layer in enumerate(model.model.layers) for name, _, _ in targets(layer)]
    for key in ("quantization", "quantization_config"):
        if isinstance(cfg.get(key), dict):
            for p in paths: cfg[key][p] = False
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    np.save(out / "rankk_basis.npy", bases[(best["arm"], best["k"])])
    rep["seconds_total"] = round(time.time() - t0, 1)
    json.dump(rep, open(out / "rankk.json", "w"), indent=1)
    json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps({"best": best, "kl_rule_met": bool(ok), "seconds_total": rep["seconds_total"]}))


if __name__ == "__main__":
    main()
