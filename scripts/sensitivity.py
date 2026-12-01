"""Sensitivity of the homology split to its 8-mismatch threshold, without retraining.

1. Nearest training positive: for every test positive, the fewest mismatches between its 41 nt core and the core of any
   training positive (all five folds) of the same modification, in any species (mm_any) and in its own dataset
   (mm_same). Done for each split given (homology and SubRNAMod's original), on the GPU (one-hot matmul).
2. Positives per bin: OUT/bin_counts.csv, how many test positives of every dataset fall in each distance bin, with
   the min, median and max of mm_any. Written whatever --min_pos is, because "this dataset has no test positive
   further than 8 mismatches from a training positive" and "it has a few but too few to score" are different facts
   about a dataset and the score table cannot tell them apart: a bin that misses --min_pos and a bin that is empty
   both show up as an absent row.
3. Score by distance: for each model, test positives are binned by mm_any and scored against all test negatives of
   their dataset; macro over datasets with >= --min_pos positives in the bin.

   AUROC ranks and never sees prevalence, so it is comparable across bins as it stands. AUPRC is not: a bin holding
   25 positives and one holding 807 are scored against the same negatives, so their chance levels differ by 30x and
   the raw numbers cannot be put on one axis. The `auprc` column therefore holds a prevalence-adjusted average
   precision -- every negative carries weight r * n_pos / n_neg, which is what subsampling the negatives to r per
   positive gives in expectation, without the resampling noise. r is --prevalence_ratio, 5 by default, the ratio the
   benchmark itself is built at, so chance is 1 / (1 + r) = 0.167 in every bin of every dataset and the column reads
   across both. `auprc_raw` keeps the unweighted number for anyone who wants it.

A model is one or more run directories: --run SPLIT:LABEL=DIR1,DIR2,... averages the probability of every row over
the directories given, which is the `test / fold_ens` ensemble cv.py builds, so these numbers sit on the same split
as the rest of the paper. Repeat --run with the same LABEL to add a seed: each --run is one replicate and the metrics
are averaged over replicates, as fold_ens is. The datasets scored are the union over the replicate's directories,
not the listing of its first one -- a per-dataset run whose dedup leaves one fold with nothing to fit still has four
fold models, and reading the first directory alone would silently drop the dataset instead of ensembling the four.

--reuse_nearest loads OUT/nearest_<split>.parquet instead of recomputing step 1, which is the only GPU work here.
The masks depend on the split and the data, not on which models are scored, so adding a model to the comparison
must not cost another pass over 18.8 M cores.

usage: python sensitivity.py --out runs_h/sensitivity --split homology=prep_h --split original=prep_orig \
         --run homology:HiRM=runs_h/E14/cnnbilstm_all_pair_hier_temp05_ffull_s0 ...
       python sensitivity.py --out runs_h/sensitivity --split homology=prep_h --reuse_nearest --min_pos 1 \
         --run homology:HiRM=runs_h/P/confirm/cnnbilstm_all_pair_winner_f0_s0,...f4_s0 ...
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--split", action="append", required=True, help="NAME=PREP_DIR")
p.add_argument("--run", action="append", default=[], help="SPLIT:LABEL=DIR[,DIR...] -- dirs are averaged (fold_ens); repeat for seeds")
p.add_argument("--min_pos", type=int, default=10)
p.add_argument("--prevalence_ratio", type=float, default=5.0, help="negatives per positive the AUPRC column is adjusted to")
p.add_argument("--reuse_nearest", action="store_true", help="load OUT/nearest_<split>.parquet instead of recomputing step 1")
args = p.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BINS = [(0, 8, "0-8"), (9, 12, "9-12"), (13, 16, "13-16"), (17, 41, ">=17")]
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def onehot(X, rows):
    order = np.argsort(rows)
    core = np.empty((len(rows), 41), dtype=np.uint8)
    c = (X.shape[1] - 1) // 2
    core[order] = X[rows[order], c - 20:c + 21]
    t = torch.from_numpy(core).to(DEVICE).long()
    return F.one_hot(t.clamp(max=4), 5)[..., :4].reshape(len(rows), -1).half()      # N matches nothing


def best_matches(Q, P, q_tile=8192, p_tile=65536):
    best = torch.zeros(len(Q), device=DEVICE, dtype=torch.float16)
    for i in range(0, len(Q), q_tile):
        q = Q[i:i + q_tile]
        b = torch.zeros(len(q), device=DEVICE, dtype=torch.float16)
        for j in range(0, len(P), p_tile):
            b = torch.maximum(b, (q @ P[j:j + p_tile].T).max(1).values)
        best[i:i + q_tile] = b
    return best.float().cpu().numpy()


def mean_prob(files):
    """average the probability of every row over the prediction files that exist (rows need not overlap).

    Same rule as cv.py: a fold whose dedup left a dataset nothing to fit wrote no pred file, and the ensemble is
    then over the folds that did write one. Returns None when no file exists at all.
    """
    files = [f for f in files if f.exists()]
    if not files:
        return None
    d = pd.concat([pd.read_parquet(f) for f in files])
    if not len(d):
        return None
    return d.groupby("row", as_index=False).agg(label=("label", "first"), prob=("prob", "mean")), len(files)


# ---- 1. nearest training positive
nearest = {}
for spec in args.split:
    name, prep = spec.split("=")
    prep = Path(prep)
    cached = OUT / f"nearest_{name}.parquet"
    if args.reuse_nearest and cached.exists():
        nearest[name] = pd.read_parquet(cached)
        log(f"{name:9s} nearest reused from {cached.name} ({len(nearest[name]):,} test positives)")
        continue
    X = np.load(prep / "seq_1001.npy", mmap_mode="r")
    meta = pd.read_parquet(prep / "meta.parquet", columns=["row", "ds", "modType", "label", "part"])
    meta = meta[meta.label == 1]
    meta["ds"], meta["modType"] = meta.ds.astype(str), meta.modType.astype(str)
    out = []
    for mod, g in meta.groupby("modType"):
        te, tr = g[g.part == -1], g[g.part != -1]
        if not len(te) or not len(tr):
            continue
        Qt = onehot(X, te.row.values)
        P = onehot(X, tr.row.values)
        mm_any = 41 - best_matches(Qt, P)
        mm_same = np.full(len(te), 41.0)
        for d, idx in te.groupby("ds").indices.items():
            trd = tr[tr.ds == d]
            if len(trd):
                mm_same[idx] = 41 - best_matches(Qt[idx], onehot(X, trd.row.values))
        out.append(te[["row", "ds", "modType"]].assign(mm_any=mm_any.round().astype(np.int16), mm_same=mm_same.round().astype(np.int16)))
        log(f"{name:9s} {mod:6s} test pos {len(te):>8,}  within 8 mm (any species) {np.mean(mm_any <= 8):.3f}")
        del Qt, P
        torch.cuda.empty_cache()
    nearest[name] = pd.concat(out)
    nearest[name].to_parquet(cached, index=False)

rows = []
for name, nd in nearest.items():
    for k in range(42):
        rows.append(dict(split=name, k=k, any_species=np.mean(nd.mm_any <= k), same_dataset=np.mean(nd.mm_same <= k),
                         any_species_macro=nd.groupby("ds").mm_any.apply(lambda s: np.mean(s <= k)).mean()))
pd.DataFrame(rows).to_csv(OUT / "curve.csv", index=False)
log("curve written")

# ---- 2. positives per bin, for every dataset, whatever --min_pos is
rows = []
for name, nd in nearest.items():
    for (d, mod), g in nd.groupby(["ds", "modType"]):
        r = dict(split=name, dataset=d, modType=mod, n_pos=len(g))
        for lo, hi, bname in BINS:
            r[f"bin_{bname}"] = int(((g.mm_any >= lo) & (g.mm_any <= hi)).sum())
        r |= dict(mm_any_min=int(g.mm_any.min()), mm_any_median=float(g.mm_any.median()), mm_any_max=int(g.mm_any.max()),
                  mm_same_min=int(g.mm_same.min()), mm_same_max=int(g.mm_same.max()))
        rows.append(r)
bc = pd.DataFrame(rows)
bc.to_csv(OUT / "bin_counts.csv", index=False)
log(f"bin_counts written: {len(bc)} rows, "
    f"{int((bc.mm_any_max <= 8).sum())} datasets with no test positive beyond 8 mismatches")

# ---- 3. score by distance
reps_by_label = {}
for spec in args.run:
    split_label, dirs = spec.split("=", 1)
    split, label = split_label.split(":")
    reps_by_label.setdefault((split, label), []).append([Path(x) for x in dirs.split(",")])

res = []
for (split, label), reps in reps_by_label.items():
    nd = nearest[split].set_index("row")
    acc = {}
    for rep_i, rep in enumerate(reps):
        names = sorted({f.stem[5:] for r in rep for f in r.glob("pred_*.parquet")})
        for d in names:
            if "_x" in d:                                # held-out-species scores, not the dataset's own head
                continue
            got = mean_prob([r / f"pred_{d}.parquet" for r in rep])
            if got is None:
                continue
            pr, n_models = got
            neg = pr[pr.label == 0].prob.values
            pos = pr[pr.label == 1]
            if not len(neg) or not len(pos):
                continue
            mm = nd.mm_any.reindex(pos.row.values).values
            for lo, hi, bname in BINS:
                sel = pos.prob.values[(mm >= lo) & (mm <= hi)]
                if len(sel) < args.min_pos:
                    continue
                y = np.r_[np.ones(len(sel)), np.zeros(len(neg))]
                s = np.r_[sel, neg]
                w = np.r_[np.ones(len(sel)), np.full(len(neg), args.prevalence_ratio * len(sel) / len(neg))]
                acc.setdefault((d, bname), []).append(dict(
                    n_pos=len(sel), n_neg=len(neg), n_models=n_models, replicate=rep_i,
                    auroc=roc_auc_score(y, s),
                    auprc=average_precision_score(y, s, sample_weight=w),
                    auprc_raw=average_precision_score(y, s)))
    for (d, bname), xs in acc.items():
        res.append(dict(split=split, model=label, dataset=d, bin=bname,
                        n_rep=len(xs), n_pos=xs[0]["n_pos"], n_neg=xs[0]["n_neg"],
                        n_models=int(np.mean([x["n_models"] for x in xs])),
                        chance=1.0 / (1.0 + args.prevalence_ratio),
                        **{k: float(np.mean([x[k] for x in xs])) for k in ("auroc", "auprc", "auprc_raw")}))
    log(f"score by distance: {split} {label} ({len(reps)} replicate(s))")

r = pd.DataFrame(res)
if len(r):
    r = r.sort_values(["split", "model", "dataset", "bin"])
    r.to_csv(OUT / "score_by_distance.csv", index=False)
    r[["split", "model", "dataset", "bin", "n_pos", "auroc"]].to_csv(OUT / "auroc_by_distance.csv", index=False)
    print(r.groupby(["split", "model", "bin"]).agg(datasets=("dataset", "size"), positives=("n_pos", "sum"),
                                                   macro_auroc=("auroc", "mean"), macro_auprc=("auprc", "mean")).round(3).to_string())
log("done")
