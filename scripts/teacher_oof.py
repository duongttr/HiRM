"""Per-dataset teachers for distilling frozen foundation models into PanRM-BiLSTM, with out-of-fold teacher logits.

1. Teacher choice (fold-0 validation only, the test part is never read): for every dataset, the frozen foundation-model
   head (E8 RNA-FM, E10 SpliceBERT / HyenaDNA / NTv3 / DNABERT-2) with the highest validation AUPRC teaches it if that
   AUPRC beats PanRM-BiLSTM's (E1) by more than --margin; otherwise the dataset has no teacher. The validation rows are
   the same for all of them (same fold, same 20000-row cap).
2. Out-of-fold logits: a teacher never scores rows it was trained on. The training parts (1..4 for --fold 0, 0..4 for
   --fold -1) are cross-fitted: for each part k the teacher's head (PanRM readout on its frozen features, pair loss,
   shared over all datasets) is trained on the other parts for its fold-0 best epoch count, then scores the pair members
   of part k of the datasets it teaches. Pairs and dedup masks are exactly the student's.

Outputs OUT/teacher_f{0|full}.parquet (row, logit, teacher) and OUT/teacher_choice.csv.

usage: python teacher_oof.py --data prep_h --runs runs_h --fold 0 --out runs_h/E11
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--runs", required=True)
p.add_argument("--fold", type=int, required=True)
p.add_argument("--out", required=True)
p.add_argument("--fms", default="rnafm,splicebert,hyenadna,ntv3,dnabert2")
p.add_argument("--margin", type=float, default=0.0)
p.add_argument("--batch_pairs", type=int, default=256)
p.add_argument("--max_pairs_per_dataset", type=int, default=30000)
p.add_argument("--min_pairs_per_dataset", type=int, default=256)
args = p.parse_args()
DATA, RUNS, OUT = Path(args.data), Path(args.runs), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda")
T0 = time.time()
FOLDTAG = "full" if args.fold == -1 else str(args.fold)
EXP = dict(rnafm="E8", splicebert="E10", hyenadna="E10", ntv3="E10", dnabert2="E10")
FEATDIR = dict(rnafm="rnafm", splicebert="fm_splicebert", hyenadna="fm_hyenadna", ntv3="fm_ntv3", dnabert2="fm_dnabert2")


def log(msg):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {msg}", flush=True)


# ---- 1. teacher choice on fold-0 validation -------------------------------------------------------------------------
e1 = pd.read_csv(RUNS / "E1/cnnbilstm_all_pair_f0_s0/results.csv").set_index("dataset")
val = {"PanRM-BiLSTM": e1.val_auprc}
epochs = {}
for fm in args.fms.split(","):
    f = RUNS / EXP[fm] / f"{fm}_all_pair_f0_s0/results.csv"
    if f.exists():
        r = pd.read_csv(f).set_index("dataset")
        val[fm], epochs[fm] = r.val_auprc, int(r.best_epoch.iloc[0])
V = pd.DataFrame(val)
fms = [c for c in V.columns if c != "PanRM-BiLSTM"]
best = V[fms].idxmax(axis=1)
gain = V[fms].max(axis=1) - V["PanRM-BiLSTM"]
choice = pd.DataFrame(dict(teacher=best.where(gain > args.margin), teacher_val_auprc=V[fms].max(axis=1),
                           panrm_val_auprc=V["PanRM-BiLSTM"], gain=gain)).round(4)
choice.to_csv(OUT / "teacher_choice.csv")
log(f"teachers: {choice.teacher.value_counts().to_dict()}, no teacher: {int(choice.teacher.isna().sum())} datasets")

# ---- 2. out-of-fold teacher logits ----------------------------------------------------------------------------------
meta = pd.read_parquet(DATA / "meta.parquet", columns=["row", "ds", "label", "part", "pairID", "ctx"])
meta["ds"] = meta.ds.astype(str)
DATASETS = meta[meta.label == 1].groupby("ds").size().sort_values(kind="stable").index.tolist()
DS_INDEX = {d: i for i, d in enumerate(DATASETS)}
SPECIES = sorted({d.split("__")[0] for d in DATASETS})
MODS = sorted({d.split("__")[1] for d in DATASETS})
DS_SP = torch.tensor([SPECIES.index(d.split("__")[0]) for d in DATASETS], device=DEVICE)
DS_MOD = torch.tensor([MODS.index(d.split("__")[1]) for d in DATASETS], device=DEVICE)
PART = pd.Series(meta.part.values, index=meta.row.values)
cache = torch.load(RUNS / f"E1/dedup_cnnbilstm_all_pair_f{FOLDTAG}_88ds.pt", weights_only=False)
CTX_W, DIGITS = np.array([1, 2, 1, 2, 1]), np.array([625, 125, 25, 5, 1])


def ctx_score(neg_ctx, pos_ctx):
    return ((((neg_ctx[:, None] // DIGITS) % 5) == ((pos_ctx[:, None] // DIGITS) % 5)) * CTX_W).sum(1)


def make_pairs(g):                                   # identical to panrm_train.py (1:1 context-matched)
    pos, neg = g[g.label == 1], g[g.label == 0]
    neg = neg[neg.pairID >= 0].sample(frac=1.0, random_state=0) if len(neg) else neg
    neg_all = g[g.label == 0]
    if len(neg):
        pctx = dict(zip(pos.row.values, pos.ctx.values))
        sc = ctx_score(neg.ctx.values.astype(np.int64), np.array([pctx.get(r, -1) for r in neg.pairID.values]).clip(0))
        neg = neg.assign(_s=sc).sort_values("_s", ascending=False, kind="stable")
    first = neg.drop_duplicates("pairID")
    first = first[first.pairID.isin(pos.row)]
    rest = neg_all[~neg_all.row.isin(first.row)].sample(frac=1.0, random_state=0)
    neg = pd.concat([first, rest]).head(len(pos))
    matched = neg[neg.pairID.isin(pos.row)].drop_duplicates("pairID")
    rest_pos = pos[~pos.row.isin(matched.pairID)].row.values
    rest_neg = neg[~neg.row.isin(matched.row)].row.values
    n = min(len(rest_pos), len(rest_neg))
    return np.concatenate([matched.pairID.values, rest_pos[:n]]), np.concatenate([matched.row.values, rest_neg[:n]])


PAIRS = {}
for d, g in meta.groupby("ds", sort=False):
    pr, nr = make_pairs(g[(g.part != -1) & (g.part != args.fold)])
    k = cache["keep"].get(d)
    if k is not None:
        k = k.numpy()
        pr, nr = pr[k], nr[k]
    PAIRS[d] = (pr, nr, PART.reindex(pr).values)      # a pair's members share a block, hence a part
parts = sorted(set(range(5)) - {args.fold})
log(f"pairs rebuilt, cross-fitting over parts {parts}")


class Head(nn.Module):                               # panrm_train.RnaFmHead
    def __init__(self, feat_dim, n, d=128, dropout=0.3):
        super().__init__()
        self.norm, self.drop = nn.LayerNorm(feat_dim), nn.Dropout(dropout)
        self.proj = nn.Sequential(nn.Linear(feat_dim, d), nn.GELU())
        self.cond_ds, self.cond_sp, self.cond_mod = nn.Embedding(n, d), nn.Embedding(len(SPECIES), d), nn.Embedding(len(MODS), d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout))
        self.head_w, self.head_b = nn.Embedding(n, d), nn.Embedding(n, 1)
        nn.init.normal_(self.head_w.weight, std=d ** -0.5)
        nn.init.zeros_(self.head_b.weight)

    def forward(self, x, ds):
        z = self.proj(self.drop(self.norm(x))) + self.cond_ds(ds) + self.cond_sp(DS_SP[ds]) + self.cond_mod(DS_MOD[ds])
        return (self.mlp(z) * self.head_w(ds)).sum(-1) + self.head_b(ds).squeeze(-1)


def fit(feats, train_sets, n_epochs, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = {d: (feats(pr).to(DEVICE), feats(nr).to(DEVICE)) for d, (pr, nr) in train_sets.items() if len(pr)}   # on the GPU
    model = Head(next(iter(X.values()))[0].shape[1], len(DATASETS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    steps = sum(max(min(len(a), args.max_pairs_per_dataset), args.min_pairs_per_dataset) for a, _ in X.values()) // args.batch_pairs
    warm = min(200, max(1, steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    for _ in range(n_epochs):
        model.train()
        sel = []
        for d, (a, _) in X.items():
            n = len(a)
            idx = rng.permutation(n)[:args.max_pairs_per_dataset]
            if len(idx) < args.min_pairs_per_dataset:
                idx = np.concatenate([idx, rng.choice(n, args.min_pairs_per_dataset - len(idx))])
            sel += [(DS_INDEX[d], i) for i in idx]
        sel = np.array(sel)
        rng.shuffle(sel)
        for i in range(0, len(sel), args.batch_pairs):
            b = sel[i:i + args.batch_pairs]
            groups = {}
            for j, k in b:
                groups.setdefault(j, []).append(k)
            xp = torch.cat([X[DATASETS[j]][0][torch.as_tensor(ks, device=DEVICE)] for j, ks in groups.items()])
            xn = torch.cat([X[DATASETS[j]][1][torch.as_tensor(ks, device=DEVICE)] for j, ks in groups.items()])
            ds = torch.cat([torch.full((len(ks),), j, dtype=torch.long) for j, ks in groups.items()]).to(DEVICE)
            n = len(xp)
            x = torch.cat([xp, xn]).float()
            y = torch.cat([torch.ones(n), torch.zeros(n)]).to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16):
                logit = model(x, torch.cat([ds, ds]))
            logit = logit.float()
            loss = F.binary_cross_entropy_with_logits(logit, y) + F.softplus(logit[n:] - logit[:n]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model.eval()


out = []
for fm in [f for f in fms if (choice.teacher == f).any()]:
    F_ = np.load(DATA / FEATDIR[fm] / "feats.npy", mmap_mode="r")
    rowmap = np.load(DATA / FEATDIR[fm] / "rowmap.npy")

    def feats(rows, F_=F_, rowmap=rowmap):
        idx = rowmap[np.asarray(rows, dtype=np.int64)]
        order = np.argsort(idx)
        x = np.empty((len(idx), F_.shape[1]), dtype=np.float16)
        x[order] = F_[idx[order]]
        return torch.from_numpy(x)

    taught = choice.index[choice.teacher == fm].tolist()
    for k in parts:
        t = time.time()
        train_sets = {d: (pr[pp != k], nr[pp != k]) for d, (pr, nr, pp) in PAIRS.items()}
        model = fit(feats, train_sets, epochs[fm], seed=k)
        with torch.no_grad():
            for d in taught:
                pr, nr, pp = PAIRS[d]
                rows = np.concatenate([pr[pp == k], nr[pp == k]])
                if not len(rows):
                    continue
                lg = []
                for i in range(0, len(rows), 8192):
                    xb = feats(rows[i:i + 8192]).to(DEVICE).float()
                    with torch.autocast("cuda", dtype=torch.float16):
                        lg.append(model(xb, torch.full((len(xb),), DS_INDEX[d], device=DEVICE)).float().cpu())
                out.append(pd.DataFrame(dict(row=rows, logit=torch.cat(lg).numpy(), teacher=fm)))
        log(f"{fm}: part {k} scored for {len(taught)} datasets in {(time.time() - t) / 60:.1f} min")
res = pd.concat(out).drop_duplicates("row") if out else pd.DataFrame(columns=["row", "logit", "teacher"])
res.to_parquet(OUT / f"teacher_f{FOLDTAG}.parquet", index=False)
log(f"{len(res):,} teacher logits written")
