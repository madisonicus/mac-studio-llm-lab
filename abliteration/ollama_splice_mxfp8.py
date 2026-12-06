"""Splice the abliteration delta of an MLX bf16 export into an Ollama MLX-runner model.

For each tensor that the export stores as bf16 (the edited modules):
  delta = W_export(bf16) - dequant(W_base 4-bit affine)
  W_new = dequant(W_ollama mxfp8) + delta  -> requantized to mxfp8 g32
Writes new tensor blobs and a new manifest to a staging dir. Does not touch the
Ollama store; install is a separate copy step.

usage: ollama_splice.py SRC_MANIFEST BLOBS EXPORT_DIR BASE_DIR STAGE_DIR
"""
import hashlib, json, os, struct, sys
import numpy as np
import mlx.core as mx

src_manifest, blobs, export_dir, base_dir, stage = sys.argv[1:6]
os.makedirs(os.path.join(stage, "blobs"), exist_ok=True)

def st_index(d):
    p = os.path.join(d, "model.safetensors.index.json")
    return json.load(open(p))["weight_map"]

def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n

_hcache = {}
def read_tensor(d, wm, key):
    path = os.path.join(d, wm[key])
    if path not in _hcache:
        _hcache[path] = st_header(path)
    hdr, base = _hcache[path]
    t = hdr[key]
    a, b = t["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        buf = f.read(b - a)
    dt = t["dtype"]
    if dt == "BF16":
        return mx.array(np.frombuffer(buf, dtype=np.uint16).reshape(t["shape"])).view(mx.bfloat16)
    npdt = {"U32": np.uint32, "U8": np.uint8, "F32": np.float32, "F16": np.float16}[dt]
    return mx.array(np.frombuffer(buf, dtype=npdt).reshape(t["shape"]))

ex_wm, base_wm = st_index(export_dir), st_index(base_dir)
base_cfg = json.load(open(os.path.join(base_dir, "config.json")))
qcfg = base_cfg.get("quantization", {})
gs, bits = qcfg.get("group_size", 64), qcfg.get("bits", 4)

edited = sorted(k for k in ex_wm if k.endswith(".weight")
                and k[:-len("weight")] + "scales" not in ex_wm
                and k[:-len("weight")] + "scales" in base_wm)

man = json.load(open(src_manifest))
by_name = {l.get("name"): i for i, l in enumerate(man["layers"])}
report = []
for k in edited:
    oname = k.replace("model.layers.", "model.language_model.layers.", 1)
    li = by_name[oname]
    layer = man["layers"][li]
    bpath = os.path.join(blobs, layer["digest"].replace(":", "-"))
    hdr, hbase = st_header(bpath)
    assert hdr.get("__metadata__", {}).get("quant_type") == "mxfp8", (k, hdr.get("__metadata__"))
    w, s = hdr[oname], hdr[oname + ".scale"]
    raw = open(bpath, "rb").read()
    Wq = mx.array(np.frombuffer(raw[hbase + w["data_offsets"][0]:hbase + w["data_offsets"][1]], dtype=np.uint32).reshape(w["shape"]))
    Sq = mx.array(np.frombuffer(raw[hbase + s["data_offsets"][0]:hbase + s["data_offsets"][1]], dtype=np.uint8).reshape(s["shape"]))
    W_o = mx.dequantize(Wq, Sq, None, group_size=32, bits=8, mode="mxfp8").astype(mx.float32)

    pre = k[:-len("weight")]
    W_b = mx.dequantize(read_tensor(base_dir, base_wm, k), read_tensor(base_dir, base_wm, pre + "scales"),
                        read_tensor(base_dir, base_wm, pre + "biases"), group_size=gs, bits=bits).astype(mx.float32)
    W_e = read_tensor(export_dir, ex_wm, k).astype(mx.float32)
    assert W_e.shape == W_b.shape == W_o.shape, (k, W_e.shape, W_b.shape, W_o.shape)
    delta = W_e - W_b
    target = W_o + delta
    nq = mx.quantize(target.astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8")
    back = mx.dequantize(nq[0], nq[1], None, group_size=32, bits=8, mode="mxfp8").astype(mx.float32)
    dn = float(mx.linalg.norm(delta)); on = float(mx.linalg.norm(W_o))
    err = float(mx.linalg.norm(back - target))
    # how much of the delta survives requantization: project (back - W_o) on delta
    kept = float(mx.sum((back - W_o) * delta)) / (dn * dn) if dn else 0.0
    report.append({"tensor": k, "rel_delta": dn / on, "requant_err_over_delta": err / dn if dn else 0.0,
                   "delta_kept": kept})

    qw, qs = np.array(nq[0]), np.array(nq[1])
    assert qw.shape == tuple(w["shape"]) and qs.dtype == np.uint8 and qs.shape == tuple(s["shape"])
    wb, sb = qw.tobytes(), qs.tobytes()
    h = {"__metadata__": {"quant_type": "mxfp8"},
         oname: {"dtype": "U32", "shape": list(qw.shape), "data_offsets": [0, len(wb)]},
         oname + ".scale": {"dtype": "U8", "shape": list(qs.shape), "data_offsets": [len(wb), len(wb) + len(sb)]}}
    hj = json.dumps(h, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    data = struct.pack("<Q", len(hj)) + hj + wb + sb
    dig = hashlib.sha256(data).hexdigest()
    open(os.path.join(stage, "blobs", "sha256-" + dig), "wb").write(data)
    man["layers"][li] = dict(layer, digest="sha256:" + dig, size=len(data))
    mx.clear_cache()

man["layers"] = [l for l in man["layers"] if l["mediaType"] != "application/vnd.docker.distribution.manifest.v2+json"]
mj = json.dumps(man, separators=(",", ":")).encode()
open(os.path.join(stage, "manifest.json"), "wb").write(mj)
json.dump(report, open(os.path.join(stage, "splice_report.json"), "w"), indent=1)
r = np.array([[x["rel_delta"], x["requant_err_over_delta"], x["delta_kept"]] for x in report])
print(json.dumps({"tensors": len(report), "rel_delta_max": float(r[:, 0].max()),
                  "requant_err_over_delta_max": float(r[:, 1].max()),
                  "delta_kept_min": float(r[:, 2].min()), "delta_kept_mean": float(r[:, 2].mean()),
                  "manifest_layers": len(man["layers"])}))
