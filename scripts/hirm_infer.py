"""Load a trained HiRM (model.pt from panrm_train.py), print its architecture module by module, trace one batch
through it, check its probabilities against the run's saved test predictions, and time inference.

usage: python hirm_infer.py --model runs_h/E14/cnnbilstm_all_pair_hier_temp06_ffull_s0 --data prep_h --out runs_h/arch
Writes OUT/architecture.txt, OUT/modules.csv (parameters per module), OUT/shapes.csv (tensor shapes through one
batch), OUT/sample_predictions.csv.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hirm_model import HiRM

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, help="run directory with model.pt and pred_<dataset>.parquet")
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--datasets", default="hg38__m6A,mm10__m6A,hg38__Y,sacCer3__D,hg38__m5C")
p.add_argument("--n", type=int, default=8, help="test sequences per dataset (half positive)")
args = p.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


model, ck = HiRM.load(Path(args.model) / "model.pt")
model.to(DEV)
cfg = ck["config"]
say(f"HiRM from {args.model}")
say(f"config: token {cfg['token_dim']}, conv {cfg['conv_channels']} x k{tuple(cfg['conv_kernels'])}, BiLSTM {cfg['lstm_hidden']} x "
    f"{cfg['lstm_layers']}, embed {cfg['embed_dim']}, dropout {cfg['dropout']}")
say(f"{len(model.datasets)} datasets, {len(model.species)} species, {len(model.mods)} modifications")
say(f"species: {', '.join(model.species)}")
say(f"modifications: {', '.join(model.mods)}")
say()
say(str(model))
say()

# ---- parameters per module ----
rows = []
for part in ["encoder", "readout", "cond", "trunk", "head"]:
    for name, mod in getattr(model, part).named_children():
        n = sum(t.numel() for t in mod.parameters())
        rows.append(dict(part=part, module=name, params=n))
    for name, t in getattr(model, part).named_parameters(recurse=False):
        rows.append(dict(part=part, module=name, params=t.numel()))
mods = pd.DataFrame(rows)
mods["share"] = (mods.params / mods.params.sum() * 100).round(1)
mods.to_csv(OUT / "modules.csv", index=False)
say(mods.to_string(index=False))
say(mods.groupby("part", sort=False).params.sum().to_string())
say(f"total {mods.params.sum():,}")
say()

# ---- one batch of real test sequences ----
X = np.load(Path(args.data) / "seq_1001.npy", mmap_mode="r")
meta = pd.read_parquet(Path(args.data) / "meta.parquet", columns=["row", "ds", "label", "part"])
meta["ds"] = meta.ds.astype(str)
picked = []
for d in [d for d in args.datasets.split(",") if d in model.datasets] or model.datasets[-5:]:
    g = meta[(meta.ds == d) & (meta.part == -1)]
    for y in (1, 0):
        picked.append(g[g.label == y].head(args.n // 2))
picked = pd.concat(picked)
x = torch.from_numpy(np.stack([X[r] for r in picked.row.values])).long().to(DEV)
ds = torch.tensor([model.datasets.index(d) for d in picked.ds], device=DEV)

shapes = []


def hook(name):
    def f(_, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        shapes.append(dict(module=name, input=tuple(inp[0].shape) if inp else (), output=tuple(o.shape)))
    return f


hooks = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
         if n and n.count(".") <= 2 and not isinstance(m, (torch.nn.ModuleList, torch.nn.Sequential))]
with torch.no_grad():
    sp, md = model.ds_sp[ds], model.ds_mod[ds]
    states = model.encoder(x)
    q = model.cond.cond_mod(md) + model.cond.cond_sp(sp)        # query of the attnmod pooling (ignored otherwise)
    z_seq, attn_w = model.readout(states, q)
    z = model.cond(z_seq, ds, sp, md, model.cond_parts)
    h = model.trunk(z)
    logit = model.head(h, ds, md)
    logit_mod_only = (h * model.head.mod_w(md)).sum(-1) + model.head.mod_b(md).squeeze(-1)
for k in hooks:
    k.remove()
sh = pd.DataFrame(shapes)
sh.to_csv(OUT / "shapes.csv", index=False)
say(f"input x {tuple(x.shape)} (tokens A C G U N = 0..4), ds {tuple(ds.shape)}")
say(sh.to_string(index=False))
say(f"encoder states {tuple(states.shape)} -> readout {tuple(z_seq.shape)} -> + conditioning {tuple(z.shape)} -> trunk "
    f"{tuple(h.shape)} -> logit {tuple(logit.shape)}")
say()

# ---- predictions vs the run's saved test predictions ----
prob = torch.sigmoid(logit).cpu().numpy()
saved = pd.concat([pd.read_parquet(f, columns=["row", "prob"]) for d in picked.ds.unique()
                   for f in [Path(args.model) / f"pred_{d}.parquet"] if f.exists()]).set_index("row").prob
mid = (x.shape[1] - 1) // 2
res = picked.assign(centre=[ "ACGUN"[int(t)] for t in x[:, mid].cpu()],
                    core=["".join("ACGUN"[int(t)] for t in s[mid - 10:mid + 11]) for s in x.cpu()],
                    prob=prob.round(4), prob_saved=saved.reindex(picked.row.values).values.round(4),
                    prob_mod_head_only=torch.sigmoid(logit_mod_only).cpu().numpy().round(4),
                    attn_peak=(attn_w.argmax(1) - mid).cpu().numpy(),
                    attn_top_share=attn_w.max(1).values.cpu().numpy().round(4))
res.to_csv(OUT / "sample_predictions.csv", index=False)
say(res.drop(columns=["part"]).to_string(index=False))
say(f"max |prob - saved test prediction| = {np.nanmax(np.abs(res.prob - res.prob_saved)):.2e} (saved ones ran under fp16 autocast)")
say()

# ---- inference speed ----
def bench(dev, n, bs):
    m = model.to(dev)
    xb = torch.randint(0, 4, (bs, x.shape[1]), device=dev)
    db = torch.zeros(bs, dtype=torch.long, device=dev)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        m(xb, db)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(n // bs):
            m(xb, db)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - t) / (n // bs * bs) * 1000


if DEV.type == "cuda":
    say(f"GPU {torch.cuda.get_device_name(0)}: {bench(DEV, 8192, 1024):.3f} ms per sequence (batch 1024, fp16)")
torch.set_num_threads(8)
say(f"CPU (8 threads): {bench(torch.device('cpu'), 256, 64):.2f} ms per sequence (batch 64, fp32)")
(OUT / "architecture.txt").write_text("\n".join(lines) + "\n")
