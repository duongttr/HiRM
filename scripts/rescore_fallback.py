"""Fix 1 for datasets without training data: score them with the head of the same modification in another species.

A dataset left with fewer than --min_pairs training pairs after dedup has an untrained head (and dataset embedding), so
its test AUROC is a coin flip. Here its test rows are re-scored by the same model with the head of the donor dataset:
the same-modification dataset with the most training pairs (the held-out-species setting of E6). Nothing is retrained.

usage: python rescore_fallback.py --data prep_h --run runs_h/E1/cnnbilstm_all_pair_ffull_s0 [--min_pairs 20]
writes <run>/results_fallback.csv (all datasets; the rescored ones carry head_from = the donor)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--run", required=True)
p.add_argument("--min_pairs", type=int, default=20)
args = p.parse_args()
RUN = Path(args.run)
DEVICE = torch.device("cuda")
ck = torch.load(RUN / "model.pt", weights_only=False)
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

    def forward(self, x, ds, sp):
        h = self.tok(x).transpose(1, 2)
        h = self.drop(torch.cat([F.relu(conv(h)) for conv in self.convs], dim=1)).transpose(1, 2)
        out, _ = self.lstm(h)
        w = torch.softmax(self.attn(out).squeeze(-1), dim=1)
        pooled = torch.cat([(out * w.unsqueeze(-1)).sum(1), out[:, (x.shape[1] - 1) // 2], out.max(1).values], dim=1)
        # donor dataset's embedding + head, but the recipient's own species embedding (trained on its other datasets)
        z = self.mlp(self.proj(self.drop(pooled)) + self.cond_ds(ds) + self.cond_sp(sp) + self.cond_mod(DS_MOD[ds]))
        return (z * self.head_w(ds)).sum(-1) + self.head_b(ds).squeeze(-1)


model = SharedCNNBiLSTM(cfg, len(DATASETS))
model.load_state_dict(ck["state_dict"])
model = model.eval().to(DEVICE)
X = np.load(Path(args.data) / "seq_1001.npy", mmap_mode="r")
meta = pd.read_parquet(Path(args.data) / "meta.parquet", columns=["row", "ds", "label", "part"])
meta["ds"] = meta.ds.astype(str)
res = pd.read_csv(RUN / "results.csv").set_index("dataset")
res["kept"] = res.train_pairs - res.train_pairs_dropped
out = res.copy()
for d in res.index[res.kept < args.min_pairs]:
    mod = d.split("__")[1]
    donors = res[(res.modification == mod) & (res.kept >= args.min_pairs)]
    if not len(donors):
        continue
    donor = donors.kept.idxmax()
    te = meta[(meta.ds == d) & (meta.part == -1)].sort_values("row")
    x = torch.from_numpy(np.asarray(X[te.row.values]))
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            xb = x[i:i + 1024].to(DEVICE).long()
            ds = torch.full((len(xb),), DATASETS.index(donor), device=DEVICE)
            sp = torch.full((len(xb),), SPECIES.index(d.split("__")[0]), device=DEVICE)
            with torch.autocast("cuda", dtype=torch.float16):
                probs.append(torch.sigmoid(model(xb, ds, sp)).float().cpu())
    prob, y = torch.cat(probs).numpy(), te.label.values.astype(int)
    thr = float(res.loc[donor, "threshold"])
    out.loc[d, ["test_auroc", "test_auprc", "test_mcc", "head_from", "threshold"]] = [
        round(roc_auc_score(y, prob), 4), round(average_precision_score(y, prob), 4), round(matthews_corrcoef(y, prob >= thr), 4), donor, thr]
    print(f"{d:24s} kept {int(res.loc[d, 'kept']):3d} pairs: own head AUROC {res.loc[d, 'test_auroc']:.3f} -> {donor} head {out.loc[d, 'test_auroc']:.3f}", flush=True)
out.reset_index().to_csv(RUN / "results_fallback.csv", index=False)
print(f"macro test AUROC {res.test_auroc.mean():.4f} -> {out.test_auroc.mean():.4f}")
