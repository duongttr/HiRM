"""In-silico mutagenesis of a trained PanRM / HiRM (per-dataset or hierarchical head): which nucleotides around a site drive its prediction, per modification.

For each modification, one dataset (human when it has one, else the one with most test positives) and up to --n test
positives the model scores above its threshold. Every nucleotide within +-FLANK of the centre is mutated to each of the
three other bases (the centre itself is left alone: it is the modified base); the effect of a position is
logit(original) - mean logit(mutants). Positive = the original base supports the call.

Outputs OUT/ism_<dataset>.npz: effect [n, 2*FLANK+1], onehot [n, 2*FLANK+1, 4] (A C G T), and a wide profile of the mean
absolute effect over +-WIDE (every nucleotide) to show how far the model looks.

usage: python ism.py --data prep_h --run runs_h/E1/cnnbilstm_all_pair_ffull_s0 --out runs_h/ism
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--run", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=400)
p.add_argument("--flank", type=int, default=25)
p.add_argument("--wide", type=int, default=250)
p.add_argument("--wide_n", type=int, default=100)
args = p.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda")
T0 = time.time()

ck = torch.load(Path(args.run) / "model.pt", weights_only=False)
cfg, DATASETS, SPECIES, MODS = ck["config"], ck["datasets"], ck["species"], ck["mods"]
DS_SP = torch.tensor([SPECIES.index(d.split("__")[0]) for d in DATASETS], device=DEVICE)
DS_MOD = torch.tensor([MODS.index(d.split("__")[1]) for d in DATASETS], device=DEVICE)


class SharedCNNBiLSTM(nn.Module):                    # panrm_train.py's encoder, to load its weights
    def __init__(self, cfg, n):
        super().__init__()
        d = cfg["embed_dim"]
        self.tok = nn.Embedding(5, cfg["token_dim"], padding_idx=4)
        self.convs = nn.ModuleList([nn.Conv1d(cfg["token_dim"], cfg["conv_channels"], k, padding=k // 2) for k in cfg["conv_kernels"]])
        self.lstm = nn.LSTM(cfg["conv_channels"] * len(cfg["conv_kernels"]), cfg["lstm_hidden"], num_layers=cfg["lstm_layers"],
                            batch_first=True, bidirectional=True, dropout=cfg["dropout"] if cfg["lstm_layers"] > 1 else 0.0)
        self.attn = nn.Linear(2 * cfg["lstm_hidden"], 1)
        self.drop = nn.Dropout(cfg["dropout"])
        self.proj = nn.Sequential(nn.Linear(6 * cfg["lstm_hidden"], d), nn.GELU())
        self.cond_ds, self.cond_sp, self.cond_mod = nn.Embedding(n, d), nn.Embedding(len(SPECIES), d), nn.Embedding(len(MODS), d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg["dropout"]))
        self.head_w, self.head_b = nn.Embedding(n, d), nn.Embedding(n, 1)
        self.hier = cfg.get("hier_head", False)
        if self.hier:                                # hierarchical head: modification head + per-dataset residual
            self.mod_w, self.mod_b = nn.Embedding(len(MODS), d), nn.Embedding(len(MODS), 1)

    def forward(self, x, ds):
        h = self.tok(x).transpose(1, 2)
        h = self.drop(torch.cat([F.relu(conv(h)) for conv in self.convs], dim=1)).transpose(1, 2)
        out, _ = self.lstm(h)
        w = torch.softmax(self.attn(out).squeeze(-1), dim=1)
        pooled = torch.cat([(out * w.unsqueeze(-1)).sum(1), out[:, (x.shape[1] - 1) // 2], out.max(1).values], dim=1)
        z = self.mlp(self.proj(self.drop(pooled)) + self.cond_ds(ds) + self.cond_sp(DS_SP[ds]) + self.cond_mod(DS_MOD[ds]))
        w_head, b_head = self.head_w(ds), self.head_b(ds)
        if self.hier:
            w_head, b_head = w_head + self.mod_w(DS_MOD[ds]), b_head + self.mod_b(DS_MOD[ds])
        return (z * w_head).sum(-1) + b_head.squeeze(-1)


model = SharedCNNBiLSTM(cfg, len(DATASETS))
model.load_state_dict(ck["state_dict"])
model = model.eval().to(DEVICE)
X = np.load(Path(args.data) / "seq_1001.npy", mmap_mode="r")
L = X.shape[1]
C = (L - 1) // 2
res = pd.read_csv(Path(args.run) / "results.csv").set_index("dataset")


@torch.no_grad()
def logits(x, j, bs=2048):
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(DEVICE).long()
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(xb, torch.full((len(xb),), j, device=DEVICE)).float().cpu())
    return torch.cat(out)


def mutate_scan(x0, positions, j):
    """x0 (n, L) uint8 -> effect (n, len(positions)) = logit(x0) - mean over the 3 substitutions."""
    base = logits(x0, j)
    eff = torch.zeros(len(x0), len(positions))
    for k, pos in enumerate(positions):
        muts = []
        for s in range(1, 4):
            xm = x0.clone()
            xm[:, pos] = (xm[:, pos].long() + s) % 4       # N (4) positions stay N-free after mod 4; rare
            muts.append(logits(xm, j))
        eff[:, k] = base - torch.stack(muts).mean(0)
    return eff, base


meta = pd.read_parquet(Path(args.data) / "meta.parquet", columns=["row", "ds", "label", "part", "modType", "Assembly"])
meta["ds"] = meta.ds.astype(str)
test_pos = meta[(meta.part == -1) & (meta.label == 1)]
npos = test_pos.groupby("ds").size()
for mod in MODS:
    cands = [d for d in DATASETS if d.split("__")[1] == mod]
    d = next((c for c in cands if c.startswith("hg38__")), max(cands, key=lambda c: npos.get(c, 0)))
    j = DATASETS.index(d)
    rows = np.sort(test_pos[test_pos.ds == d].row.values)
    x = torch.from_numpy(np.asarray(X[rows]))
    base = logits(x, j)
    thr = float(res.loc[d, "threshold"])
    keep = torch.sigmoid(base) >= thr                      # the model's confident true positives
    x = x[keep][: args.n]
    t = time.time()
    near = list(range(C - args.flank, C + args.flank + 1))
    eff, _ = mutate_scan(x, near, j)
    eff[:, args.flank] = 0.0                               # the modified base itself is not mutated
    wide_pos = list(range(C - args.wide, C + args.wide + 1))
    xw = x[: args.wide_n]
    effw, _ = mutate_scan(xw, wide_pos, j)
    onehot = F.one_hot(x[:, near].long().clamp(max=3), 4).numpy().astype(np.int8)
    np.savez_compressed(OUT / f"ism_{d}.npz", effect=eff.numpy(), onehot=onehot, wide=effw.abs().mean(0).numpy(),
                        flank=args.flank, wide_half=args.wide, dataset=d, n=len(x), threshold=thr)
    print(f"[{(time.time() - T0) / 60:6.1f} min] {mod:6s} {d:24s} {len(x)} confident test positives, {time.time() - t:.0f}s", flush=True)
