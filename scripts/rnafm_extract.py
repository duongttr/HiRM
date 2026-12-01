"""Frozen foundation-model features (RNA-FM by default, or any fm_models.py adapter via --model) for every row the PanRM-RNAFM runs read (fold 0 and all-folds training pairs, fold 0's capped
validation rows, the test part), written once so the head trains without running the 100M-parameter encoder.

Per row: the RNA-FM hidden state at the centre nucleotide (640) and its mean over the 1001 nucleotides (640), float16.
The row selection repeats panrm_train.py's pairing and validation cap exactly (same helpers, same seeds).

Outputs OUT/feats.npy (float16 [n, 1280]), OUT/rowmap.npy (int32 [rows of meta], -1 = not extracted), OUT/done.txt.
Resumable: chunks already written are skipped.

usage: python rnafm_extract.py --data prep_h --out prep_h/rnafm [--model splicebert|hyenadna|dnabert2]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import rnafm

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--model", default="rnafm")
p.add_argument("--val_cap", type=int, default=20000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--chunk", type=int, default=65536)
p.add_argument("--reuse", default="", help="an existing store for the same model: its vectors keep their slots and are\n                                            copied as one block, so only the rows it lacks are embedded")
args = p.parse_args()
DATA, OUT = Path(args.data), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {msg}", flush=True)


# ---- row selection: the same helpers as panrm_train.py -----------------------------------------------------------
CTX_W = np.array([1, 2, 1, 2, 1])
DIGITS = np.array([625, 125, 25, 5, 1])


def ctx_score(neg_ctx, pos_ctx):
    return ((((neg_ctx[:, None] // DIGITS) % 5) == ((pos_ctx[:, None] // DIGITS) % 5)) * CTX_W).sum(1)


def balance_1to1(g):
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
    return pos, pd.concat([first, rest]).head(len(pos))


def make_pairs(g):
    pos, neg = balance_1to1(g)
    matched = neg[neg.pairID.isin(pos.row)].drop_duplicates("pairID")
    rest_pos = pos[~pos.row.isin(matched.pairID)].row.values
    rest_neg = neg[~neg.row.isin(matched.row)].row.values
    n = min(len(rest_pos), len(rest_neg))
    return np.concatenate([matched.pairID.values, rest_pos[:n]]), np.concatenate([matched.row.values, rest_neg[:n]])


def cap_rows(g, cap, seed=0):
    if len(g) <= cap:
        return g
    frac = cap / len(g)
    return pd.concat([x.sample(max(1, round(len(x) * frac)), random_state=seed) for _, x in g.groupby("label")])


meta = pd.read_parquet(DATA / "meta.parquet", columns=["row", "ds", "label", "part", "pairID", "ctx"])
meta["ds"] = meta.ds.astype(str)
need = [meta.row.values[meta.part.values == -1]]                         # test
FOLDS = (-1, 0, 1, 2, 3, 4)       # the 80 % run and all five CV folds: a store built for fold 0 alone leaves half the
for d, g in meta.groupby("ds", sort=False):                             # pairs of folds 1-4 without features
    for fold in FOLDS:
        tr = g[(g.part != -1) & (g.part != fold)]
        pr, nr = make_pairs(tr)
        need += [pr, nr]
        if fold != -1:
            need.append(cap_rows(g[g.part == fold], args.val_cap).row.values)   # that fold's validation rows
rows = np.unique(np.concatenate(need)).astype(np.int64)
log(f"{len(rows):,} rows needed")

# ---- extraction ----------------------------------------------------------------------------------------------------
rowmap_path = OUT / "rowmap.npy"
OLD = Path(args.reuse) if args.reuse else None
N_OLD = 0
if OLD is not None:
    old_rowmap = np.load(OLD / "rowmap.npy")
    if len(old_rowmap) != len(meta):
        raise SystemExit(f"{OLD}/rowmap.npy covers {len(old_rowmap):,} meta rows, this meta.parquet has {len(meta):,}")
    N_OLD = int(old_rowmap.max()) + 1
if not rowmap_path.exists():
    if OLD is None:
        rowmap = np.full(len(meta), -1, dtype=np.int32)
        rowmap[rows] = np.arange(len(rows), dtype=np.int32)
    else:
        # Every slot the old store uses keeps its index, so its vectors are copied as one contiguous block and no
        # existing vector can end up under another row's slot; the rows it lacks take the slots after it.
        rowmap = old_rowmap.copy()
        fresh = rows[old_rowmap[rows] < 0]
        rowmap[fresh] = (N_OLD + np.arange(len(fresh))).astype(np.int32)
        log(f"reusing {N_OLD:,} rows from {OLD}, embedding {len(fresh):,} new ones")
    np.save(rowmap_path, rowmap)
rowmap = np.load(rowmap_path)
if OLD is None:
    todo = rows
else:
    todo = rows[rowmap[rows] >= N_OLD]
    assert np.all(rowmap[todo] == N_OLD + np.arange(len(todo))), "new slots are not the contiguous block after the old ones"
TOTAL = N_OLD + len(todo)
feats = None                                       # opened once the model (and so the feature width) is known
done_path = OUT / "done.txt"
done = set(int(x) for x in done_path.read_text().split()) if done_path.exists() else set()
X = np.load(DATA / "seq_1001.npy", mmap_mode="r")
C = (X.shape[1] - 1) // 2
if args.model == "rnafm":
    model = rnafm.load().half()
    DIM = 1280

    def featurize(xb):
        h = model(rnafm.tokenize(xb))[:, 1:-1]                            # drop <cls>/<eos>
        return torch.cat([h[:, C], h.mean(1)], 1)
else:
    import fm_models
    adapter = fm_models.get(args.model)
    DIM = adapter.dim
    featurize = adapter.features
feats = np.lib.format.open_memmap(OUT / "feats.npy", mode="r+" if (OUT / "feats.npy").exists() else "w+",
                                  dtype=np.float16, shape=(TOTAL, DIM))
reused_path = OUT / "reused.txt"
if OLD is not None and not reused_path.exists():
    old_feats = np.load(OLD / "feats.npy", mmap_mode="r")
    if old_feats.shape != (N_OLD, DIM):
        raise SystemExit(f"{OLD}/feats.npy is {old_feats.shape}, expected {(N_OLD, DIM)} for model {args.model}")
    t = time.time()
    for i in range(0, N_OLD, 1 << 19):
        j = min(i + (1 << 19), N_OLD)             # clipped: feats is longer than the old store, so the last block
        feats[i:j] = old_feats[i:j]               # would otherwise reach past it into the new rows' slots
    feats.flush()
    reused_path.write_text(f"{N_OLD}\n")
    log(f"copied {N_OLD:,} reused vectors in {time.time() - t:.0f}s")
for c0 in range(0, len(todo), args.chunk):
    if c0 in done:
        continue
    t = time.time()
    rr = todo[c0:c0 + args.chunk]
    x = torch.from_numpy(np.asarray(X[rr]))
    out = np.empty((len(rr), DIM), dtype=np.float16)
    with torch.no_grad():
        for i in range(0, len(rr), args.batch):
            out[i:i + args.batch] = featurize(x[i:i + args.batch].cuda()).float().cpu().numpy()
    feats[N_OLD + c0:N_OLD + c0 + len(rr)] = out
    feats.flush()
    with open(done_path, "a") as f:
        f.write(f"{c0}\n")
    log(f"chunk {c0 // args.chunk + 1}/{(len(todo) + args.chunk - 1) // args.chunk}: {len(rr) / (time.time() - t):.0f} seq/s")
log("done")
