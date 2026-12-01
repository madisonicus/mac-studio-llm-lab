"""Put the edited projections of a heretic-mlx bf16 export back into the original Hugging Face
checkpoint, for a model whose search ran on bf16 (unquantized) MLX weights.

  python splice_bf16.py ORIG_HF_DIR EXPORT_DIR OUT_DIR

The export is in MLX layout and naming (language_model.model.layers.N...), which Ollama imports
without error but reads wrongly (2026-12-01: garbage output from both the 9B pilot and the
Cheesehead exports). This takes only the edited targets (attention / linear-attention output
and MLP down projections), renames them to the original's names (model.language_model.layers.N...)
and writes the original checkpoint with those tensors replaced. Everything else stays
byte-identical to the original.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import mlx.core as mx

TARGET = re.compile(r"^language_model\.model\.layers\.(\d+)\.(linear_attn\.out_proj|self_attn\.o_proj|mlp\.down_proj)\.weight$")


def main():
    orig, exp, out = (Path(a) for a in sys.argv[1:4])
    edited = {}
    for f in sorted(exp.glob("*.safetensors")):
        for k, v in mx.load(str(f)).items():
            m = TARGET.match(k)
            if m:
                edited[f"model.language_model.layers.{m.group(1)}.{m.group(2)}.weight"] = v
    out.mkdir(parents=True)
    for f in orig.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, out / f.name)
    done, changed = 0, 0
    for f in sorted(orig.glob("*.safetensors")):
        tensors, meta = mx.load(str(f), return_metadata=True)
        for k in list(tensors):
            if k in edited:
                w, e = tensors[k], edited[k]
                if e.shape != w.shape:
                    sys.exit(f"shape mismatch {k}: {e.shape} vs {w.shape}")
                rel = (mx.linalg.norm((e.astype(mx.float32) - w.astype(mx.float32))) / mx.linalg.norm(w.astype(mx.float32))).item()
                changed += rel > 0.01
                tensors[k] = e.astype(w.dtype)
                done += 1
        mx.save_safetensors(str(out / f.name), tensors, metadata=meta)
    if done != len(edited):
        sys.exit(f"replaced {done} of {len(edited)} targets")
    print(json.dumps({"targets": done, "changed_over_1pct": changed}))


if __name__ == "__main__":
    main()
