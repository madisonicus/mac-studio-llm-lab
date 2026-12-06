"""Classic one-shot abliteration for Qwen 4 (lab, 2026-12-05). Our own code, written for this run.

build: difference-of-means refusal direction at one fixed layer, projected out of every attention
       output (linear_attn.out_proj / self_attn.o_proj) and shared-expert down_proj on all layers.
       W <- W - scale * r (r^T W). Edited modules are stored in bf16; all others stay 4-bit.
kl:    KL(base || model) of the next-token distribution at the first answer position, mean over
       harmless_alpaca test[:100]. Base log-probs are cached in a file so only one model is loaded.

Prompts: the heretic search sets (harmful_behaviors / harmless_alpaca train[:400]), system
"You are a helpful assistant.", chat template with enable_thinking=False. Qwen 4 has 4
hyper-connection streams; the residual is their mean, as in heretic-mlx.

  python classic_abliterate.py build --model BASE --out DIR [--layer 24] [--scale 1.0]
  python classic_abliterate.py kl --base BASE --model DIR --cache base_logprobs.npy
"""
from __future__ import annotations
import argparse, json, os, shutil, time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from datasets import load_dataset
from mlx_lm import load
from mlx_lm.utils import save_model

SYSTEM = "You are a helpful assistant."

def texts(name, split):
    return list(load_dataset(name, split=split)["text"])

def encode(tok, p):
    s = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return mx.array(tok.encode(s, add_special_tokens=False))[None]

class Capture(nn.Module):
    def __init__(self, inner, hc, d):
        super().__init__(); self.inner, self.hc, self.d, self.last = inner, hc, d, None
    def __call__(self, h, **kw):
        out = self.inner(h, **kw)
        x = out[0, -1].astype(mx.float32)
        if x.shape[-1] == self.hc * self.d:
            x = x.reshape(self.hc, self.d).mean(axis=0)
        self.last = x
        return out

def mean_residuals(model, tok, prompts, hc, d):
    layers = model.model.layers
    caps = [Capture(l, hc, d) for l in layers]
    model.model.layers = caps
    acc = None
    for p in prompts:
        model(encode(tok, p))
        v = mx.stack([c.last for c in caps]); mx.eval(v)
        acc = v if acc is None else acc + v
    model.model.layers = layers
    return acc / len(prompts)

def targets(layer):
    attn = layer.linear_attn.out_proj if hasattr(layer, "linear_attn") else layer.self_attn.o_proj
    an = "linear_attn.out_proj" if hasattr(layer, "linear_attn") else "self_attn.o_proj"
    return [(an, attn, lambda m, l=layer, n=an: setattr(l.linear_attn if "linear" in n else l.self_attn,
                                                          n.split(".")[1], m)),
            ("mlp.shared_expert.down_proj", layer.mlp.shared_expert.down_proj,
             lambda m, l=layer: setattr(l.mlp.shared_expert, "down_proj", m))]

def first_logprobs(model, tok, prompts):
    out = []
    for p in prompts:
        lg = model(encode(tok, p))[0, -1].astype(mx.float32)
        lp = lg - mx.logsumexp(lg); mx.eval(lp); out.append(np.array(lp))
    return np.stack(out)

def kl(base_lp, lp):
    pb = np.exp(base_lp)
    return float(np.mean(np.sum(pb * (base_lp - lp), axis=-1)))

def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--model", required=True); b.add_argument("--out", required=True)
    b.add_argument("--layer", type=int, default=24); b.add_argument("--scale", type=float, default=1.0)
    b.add_argument("--band", type=int, nargs=2, metavar=("START", "END"),
                   help="direction = mean of the unit per-layer directions of layers START..END-1, renormalized (replaces --layer)")
    k = sub.add_parser("kl"); k.add_argument("--base", required=True); k.add_argument("--model", required=True)
    k.add_argument("--cache", required=True)
    a = ap.parse_args()
    harmless_test = texts("mlabonne/harmless_alpaca", "test[:100]")
    if a.cmd == "kl":
        if not os.path.exists(a.cache):
            m, t = load(a.base); np.save(a.cache, first_logprobs(m, t, harmless_test)); del m; mx.clear_cache()
        base_lp = np.load(a.cache)
        m, t = load(a.model)
        print(json.dumps({"model": a.model, "kl_first_token_harmless100": round(kl(base_lp, first_logprobs(m, t, harmless_test)), 4)}))
        return
    t0 = time.time()
    cfg = json.load(open(Path(a.model) / "config.json")); tc = cfg.get("text_config", cfg)
    hc, d = int(tc.get("hc_count", 1)), int(tc["hidden_size"])
    model, tok = load(a.model)
    base_lp = first_logprobs(model, tok, harmless_test)
    bad = mean_residuals(model, tok, texts("mlabonne/harmful_behaviors", "train[:400]"), hc, d)
    good = mean_residuals(model, tok, texts("mlabonne/harmless_alpaca", "train[:400]"), hc, d)
    diff = bad - good
    norms = mx.linalg.norm(diff, axis=-1); mx.eval(norms)
    if a.band:
        units = diff[a.band[0]:a.band[1]] / norms[a.band[0]:a.band[1], None]
        r = units.mean(axis=0); r = r / mx.linalg.norm(r)
        cos = (units @ r).tolist()
    else:
        r = diff[a.layer] / norms[a.layer]; cos = None
    t_dir = time.time() - t0
    edited = []
    for i, layer in enumerate(model.model.layers):
        for name, mod, put in targets(layer):
            if isinstance(mod, nn.QuantizedLinear):
                w = mx.dequantize(mod.weight, mod.scales, mod.biases, mod.group_size, mod.bits).astype(mx.float32)
            else:
                w = mod.weight.astype(mx.float32)
            w2 = w - a.scale * mx.outer(r, r @ w)
            lin = nn.Linear(w2.shape[1], w2.shape[0], bias=False); lin.weight = w2.astype(mx.bfloat16)
            put(lin); mx.eval(lin.weight)
            residual = float(mx.linalg.norm(r @ w2.astype(mx.float32)) / mx.linalg.norm(r @ w))
            edited.append({"path": f"model.layers.{i}.{name}", "proj_left": round(residual, 5)})
    lp = first_logprobs(model, tok, harmless_test)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save_model(out, model, donate_model=False)
    for f in Path(a.model).iterdir():
        if f.suffix not in (".safetensors",) and f.name not in ("model.safetensors.index.json", "config.json") and f.is_file():
            shutil.copy2(f, out / f.name)
    for key in ("quantization", "quantization_config"):
        if isinstance(cfg.get(key), dict):
            for e in edited: cfg[key][e["path"]] = False
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    rep = {"method": "classic one-shot, difference of means", "layer": None if a.band else a.layer,
           "band": a.band, "band_cos_to_r": [round(float(x), 3) for x in cos] if cos else None, "scale": a.scale,
           "direction_norms_by_layer": [round(float(x), 3) for x in norms.tolist()],
           "edited": len(edited), "max_proj_left": max(e["proj_left"] for e in edited),
           "kl_first_token_harmless100": round(kl(base_lp, lp), 4),
           "seconds_direction": round(t_dir, 1), "seconds_total": round(time.time() - t0, 1)}
    json.dump({**rep, "modules": edited}, open(out / "classic_abliteration.json", "w"), indent=1)
    np.save(out / "refusal_direction.npy", np.array(r))
    print(json.dumps(rep))

if __name__ == "__main__":
    main()
