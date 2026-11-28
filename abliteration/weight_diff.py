"""Which weights does an abliteration change? Streams one tensor at a time (CPU).

  python weight_diff.py hf   NAME BASE_HF_DIR EDITED_HF_DIR OUT.json [--rename-text-only]
  python weight_diff.py mlx  NAME BASE_HF_DIR MLX_EXPORT_DIR OUT.json [BASE_MLX_QUANT_DIR]

hf:  compares every tensor of two Hugging Face checkpoints. --rename-text-only
     maps a text-only checkpoint (model.layers.N...) onto a multimodal base
     (model.language_model.layers.N...). Tensors only in one side are listed.
mlx: compares a heretic-mlx export (MLX names) with the base. With a 4-bit
     base, the change is export minus dequantized 4-bit base (the search ran
     on 4-bit weights), measured against the bf16 base's norm.

Per changed tensor: layer, module, relative change |dW|/|W| (Frobenius), and
the rank that holds 90% of |dW|^2 (from the top 64 singular values; ">64"
when 64 are not enough).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open

torch.set_grad_enabled(False)
LAYER = re.compile(r"layers\.(\d+)\.(.+)\.weight$")


def index(d: Path) -> dict[str, Path]:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def load(path: Path, key: str) -> torch.Tensor:
    with safe_open(str(path), "pt") as h:
        return h.get_tensor(key).float()


def rank90(d: torch.Tensor) -> str:
    if d.dim() != 2 or min(d.shape) < 8:
        return "-"
    total = float((d * d).sum())
    if total == 0:
        return "0"
    q = min(64, min(d.shape))
    _, s, _ = torch.svd_lowrank(d, q=q, niter=4)
    c = torch.cumsum(s * s, 0) / total
    hit = (c >= 0.9).nonzero()
    return str(int(hit[0]) + 1) if len(hit) else f">{q}"


def record(name: str, w: torch.Tensor, d: torch.Tensor) -> dict | None:
    nw = float(torch.linalg.vector_norm(w))
    nd = float(torch.linalg.vector_norm(d))
    rel = nd / nw if nw else (0.0 if nd == 0 else float("inf"))
    if rel < 1e-4:
        return None
    m = LAYER.search(name)
    return {"tensor": name, "layer": int(m.group(1)) if m else None,
            "module": m.group(2) if m else name, "rel_change": round(rel, 5), "rank90": rank90(d)}


def hf_mode(base_dir: Path, edit_dir: Path, rename: bool) -> dict:
    bi, ei = index(base_dir), index(edit_dir)

    def to_base(k: str) -> str:
        if rename and k.startswith("model.") and not k.startswith("model.language_model."):
            return "model.language_model." + k[len("model."):]
        return k

    mapped = {to_base(k): k for k in ei}
    changed, same, shape_diff = [], 0, []
    for bk, ek in mapped.items():
        if bk not in bi:
            continue
        w, e = load(bi[bk], bk), load(ei[ek], ek)
        if w.shape != e.shape:
            shape_diff.append(bk)
            continue
        r = record(bk, w, e - w)
        if r:
            changed.append(r)
        else:
            same += 1
    only_base = sorted(k for k in bi if k not in mapped)
    only_edit = sorted(mapped[k] for k in mapped if k not in bi)
    return {"compared": len(mapped) - len(only_edit) - len(shape_diff), "unchanged": same, "changed": changed,
            "shape_mismatch": shape_diff, "only_in_base": summarize(only_base), "only_in_edit": summarize(only_edit)}


def summarize(keys: list[str]) -> dict:
    groups: dict[str, int] = {}
    for k in keys:
        g = ".".join(k.split(".")[:2])
        groups[g] = groups.get(g, 0) + 1
    return groups


def mlx_mode(base_dir: Path, exp_dir: Path, q_dir: Path | None) -> dict:
    import mlx.core as mx

    mx.set_default_device(mx.cpu)  # stay off the GPU while evals run
    target = re.compile(r"^language_model\.model\.layers\.(\d+)\.(linear_attn\.out_proj|self_attn\.o_proj|mlp\.down_proj)\.weight$")
    bi = index(base_dir)
    exp = {}
    for f in sorted(exp_dir.glob("*.safetensors")):
        exp.update(mx.load(str(f)))
    qb, qcfg = {}, None
    if q_dir:
        for f in sorted(q_dir.glob("*.safetensors")):
            qb.update(mx.load(str(f)))
        qcfg = json.loads((q_dir / "config.json").read_text())["quantization"]
    changed, same = [], 0
    for k, v in exp.items():
        m = target.match(k)
        if not m or (k[:-6] + "scales") in exp:
            continue
        hk = f"model.language_model.layers.{m.group(1)}.{m.group(2)}.weight"
        w = load(bi[hk], hk)
        e = torch.from_numpy(__import__("numpy").array(v.astype(mx.float32)))
        if q_dir:
            p = k[:-6]
            q = qcfg.get(p[:-1]) if isinstance(qcfg.get(p[:-1]), dict) else qcfg
            w0 = mx.dequantize(qb[k], qb[p + "scales"], qb.get(p + "biases"), group_size=q["group_size"], bits=q["bits"])
            d = e - torch.from_numpy(__import__("numpy").array(w0.astype(mx.float32)))
        else:
            d = e - w
        r = record(hk, w, d)
        if r:
            changed.append(r)
        else:
            same += 1
    return {"compared_targets": len(changed) + same, "unchanged_targets": same, "changed": changed,
            "note": "Only attention/linear-attention output and MLP down projections can change; the splice copies every other tensor unchanged."}


def main():
    mode, name = sys.argv[1], sys.argv[2]
    if mode == "hf":
        res = hf_mode(Path(sys.argv[3]), Path(sys.argv[4]), "--rename-text-only" in sys.argv)
        out = sys.argv[5]
    else:
        res = mlx_mode(Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[6]) if len(sys.argv) > 6 else None)
        out = sys.argv[5]
    res["name"] = name
    by_mod: dict[str, list[float]] = {}
    for c in res["changed"]:
        by_mod.setdefault(c["module"], []).append(c["rel_change"])
    res["summary"] = {m: {"tensors": len(v), "median_rel": sorted(v)[len(v) // 2], "max_rel": max(v),
                          "layers": sorted({c["layer"] for c in res["changed"] if c["module"] == m and c["layer"] is not None})}
                      for m, v in by_mod.items()}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in res if k not in ("changed",)})[:3000])


if __name__ == "__main__":
    main()
