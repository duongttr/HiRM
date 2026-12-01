"""K-fold x seeds protocol: out-of-fold thresholds, the cross-validated estimate, and the test-set numbers.

Reads the per-fold runs (valpred_<ds>.parquet, written by panrm_train.py) and the test predictions
(pred_<ds>.parquet) of any number of runs, and writes:

  oof_thresholds.csv    per dataset, the threshold maximising MCC on the pooled out-of-fold predictions
                        (every training row scored exactly once per seed, probabilities averaged over seeds).
                        This replaces the fold-0 threshold: use it with --thresholds for the 80 % runs.
  cv_per_dataset.csv    the honest generalisation estimate: AUROC / AUPRC / MCC / F1 / sensitivity / specificity
                        on the pooled OOF predictions,
                        with two dispersions: std over seeds (one pooled OOF set per seed, empty with a single seed)
                        and std over the K folds, each scored on its own held-out part -- the usual "K-fold mean
                        +- std". The test part is never read for this.
  cv_summary.csv        macro over datasets of the above, and of the test numbers below. `std_over_seeds` and
                        `std_over_folds` are the spread of THE MACRO over replicates (each replicate's macro is
                        scored, then their sd); `std_over_*_per_pair` is the older per-dataset spread, averaged
                        over datasets, which is roughly sqrt(n_datasets) larger and is not an error bar on the
                        macro.
  test_per_dataset.csv  test metrics, at the OOF threshold, of
                        single    each --full run on its own (mean +- std over seeds)
                        fold_ens  the K fold models of one seed, probabilities averaged (mean +- std over seeds)
                        all_ens   every fold model of every seed averaged (one number, no std)
  best_epochs.csv       best epoch of each fold run, for --fixed_epochs of the 80 % runs (median over runs).

The threshold is chosen on the pooled OOF predictions, so cv_mcc (which uses it) is slightly optimistic; the test
columns are clean, because the threshold never saw the test part. Report the test numbers as the headline and the CV
AUROC / AUPRC (threshold-free) as the generalisation estimate.

usage: python cv.py --folds runs_h/E26/..._f{0,1,2,3,4}_s{0,1,2} --full runs_h/E26/..._ffull_s{0,1,2} --out runs_h/E26/cv
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--folds", nargs="+", required=True, help="run directories of the K x seeds fold models")
p.add_argument("--full", nargs="*", default=[], help="run directories trained on all folds (80 %), one per seed")
p.add_argument("--out", required=True)
p.add_argument("--min_per_class", type=int, default=50, help="fewer positives or negatives in the OOF set -> threshold 0.5")
a = p.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
GRID = np.linspace(0.1, 0.9, 81)


def seed_of(run):
    m = re.search(r"_s(\d+)$", Path(run).name)
    return int(m.group(1)) if m else 0


def fold_of(run):
    m = re.search(r"_f(\d+)_s\d+$", Path(run).name)
    return int(m.group(1)) if m else -1


def datasets_of(run):
    r = pd.read_csv(Path(run) / "results.csv")
    if "head_from" in r:
        r = r[r.head_from == r.dataset]
    return r.dataset.tolist()


def datasets_of_all(runs):
    """every dataset ANY of the runs scored, in the order they are first met.

    Taken over all the fold runs rather than `datasets_of(fold_runs[0])`, which is what this used to be. A
    `--share none` run writes no prediction for a dataset whose dedup left that fold fewer than two training
    pairs, and which datasets those are differs from fold to fold -- so reading the list off one fold silently
    dropped every dataset that fold happened to fail, however many of the others had trained a model for it.
    `ASM15162v1__D` lost three fold models that way and `Ntab_TN90__Y` two, while `Xenopus_laevisv2__Y` kept
    three because fold 0 was not one of the folds that failed it. `mean_prob` already ensembles over the files
    that exist, so the union needs no other change: a dataset no fold scored still falls out at the `if not oof`
    guard below, with a line printed.
    """
    seen = {}
    for r in runs:
        for d in datasets_of(r):
            seen.setdefault(d, None)
    return list(seen)


# AUROC and AUPRC rank the probabilities and never see a threshold; the other four are counted from the hard
# calls at the OOF threshold, so they carry whatever that threshold choice is worth. Keep them in this order so a
# figure that prints them all keeps the threshold-free pair together.
METRICS = ("auroc", "auprc", "mcc", "f1", "sens", "spec")


def metrics(y, prob, thr):
    both = 0 < y.sum() < len(y)
    pred = (prob >= thr).astype(int)
    out = dict(auroc=roc_auc_score(y, prob) if both else np.nan,
               auprc=average_precision_score(y, prob) if both else np.nan,
               mcc=matthews_corrcoef(y, pred) if both else np.nan,
               f1=np.nan, sens=np.nan, spec=np.nan, n=len(y), pos=int(y.sum()))
    if both:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out["sens"] = tp / (tp + fn) if tp + fn else np.nan          # recall on the positive class
        out["spec"] = tn / (tn + fp) if tn + fp else np.nan
        out["f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return out


def mean_prob(files):
    """average the probability of every row over the given prediction files (rows need not overlap)"""
    files = [f for f in files if f.exists()]
    if not files:          # no run wrote this dataset: baselines.py skips a dataset whose pairs a fold's dedup removes entirely
        return None
    d = pd.concat([pd.read_parquet(f) for f in files])
    if not len(d):
        return None
    return d.groupby("row", as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))


fold_runs = [Path(r) for r in a.folds]
full_runs = [Path(r) for r in a.full]
seeds = sorted({seed_of(r) for r in fold_runs})
folds = sorted({fold_of(r) for r in fold_runs})
by_seed = {s: [r for r in fold_runs if seed_of(r) == s] for s in seeds}
by_fold = {f: [r for r in fold_runs if fold_of(r) == f] for f in folds}
names = datasets_of_all(fold_runs)
print(f"{len(fold_runs)} fold runs ({len(folds)} folds x {len(seeds)} seeds), {len(full_runs)} full runs, "
      f"{len(names)} datasets", flush=True)

thr_rows, cv_rows, test_rows = [], [], []
for d in names:
    # ---- out-of-fold: one set per seed (the folds are disjoint), then averaged over seeds for the threshold
    oof = {s: mean_prob([r / f"valpred_{d}.parquet" for r in by_seed[s]]) for s in seeds}
    oof = {s: o for s, o in oof.items() if o is not None and len(o)}
    if not oof:
        print(f"  {d}: no valpred_*.parquet, skipped")
        continue
    pooled = mean_prob([r / f"valpred_{d}.parquet" for r in fold_runs])
    y, prob = pooled.label.values.astype(int), pooled.prob.values
    if min(int(y.sum()), int(len(y) - y.sum())) < a.min_per_class:
        thr = 0.5
    else:
        thr = float(GRID[np.argmax([matthews_corrcoef(y, (prob >= t).astype(int)) for t in GRID])])
    thr_rows.append(dict(dataset=d, threshold=round(thr, 3), oof_n=len(y), oof_pos=int(y.sum())))

    # ---- cross-validated estimate: the pooled OOF set of each seed, and each fold on its own held-out part
    # Each replicate's own value is kept (`cv_<metric>_s<seed>`, `cv_<metric>_f<fold>`) because the macro summary
    # has to take its spread over seeds on the macro itself; averaging each dataset's spread answers a different
    # question. Dicts rather than lists so a dataset a fold could not score does not shift the other folds' labels.
    m = {s: metrics(o.label.values.astype(int), o.prob.values, thr) for s, o in oof.items()}
    per_fold = {f: mean_prob([r / f"valpred_{d}.parquet" for r in rs]) for f, rs in by_fold.items()}
    mf = {f: metrics(o.label.values.astype(int), o.prob.values, thr)
          for f, o in per_fold.items() if o is not None and len(o)}
    one = next(iter(m.values()))
    row = dict(dataset=d, oof_n=one["n"], oof_pos=one["pos"], folds=len(mf))
    for k in METRICS:
        v, vf = [x[k] for x in m.values()], [x[k] for x in mf.values()]
        row[f"cv_{k}"] = round(float(np.nanmean(v)), 4)
        row[f"cv_{k}_std_seeds"] = round(float(np.nanstd(v, ddof=1)), 4) if len(v) > 1 else np.nan
        row[f"cv_{k}_std_folds"] = round(float(np.nanstd(vf, ddof=1)), 4) if len(vf) > 1 else np.nan
        for s, x in m.items():
            row[f"cv_{k}_s{s}"] = round(float(x[k]), 4) if pd.notna(x[k]) else np.nan
        for f, x in mf.items():
            row[f"cv_{k}_f{f}"] = round(float(x[k]), 4) if pd.notna(x[k]) else np.nan
    cv_rows.append(row)

    # ---- test: single 80 % models, per-seed fold ensembles, and the ensemble of everything
    t = dict(dataset=d, threshold=round(thr, 3))
    groups = dict(single={seed_of(f): [f / f"pred_{d}.parquet"] for f in full_runs},
                  fold_ens={s: [r / f"pred_{d}.parquet" for r in by_seed[s]] for s in seeds},
                  all_ens={0: [r / f"pred_{d}.parquet" for r in fold_runs]})
    for name, sets in groups.items():
        got = {j: mean_prob(fs) for j, fs in sets.items()}
        got = {j: g for j, g in got.items() if g is not None and len(g)}
        if not got:
            continue
        m = {j: metrics(g.label.values.astype(int), g.prob.values, thr) for j, g in got.items()}
        one = next(iter(m.values()))
        t["test_n"], t["test_pos"] = one["n"], one["pos"]
        for k in METRICS:
            v = [x[k] for x in m.values()]
            t[f"{name}_{k}"] = round(float(np.nanmean(v)), 4)
            for j, x in m.items():          # kept so the summary can take its spread on the macro, not per dataset
                t[f"{name}_{k}_s{j}"] = round(float(x[k]), 4) if pd.notna(x[k]) else np.nan
            if len(v) > 1:
                t[f"{name}_{k}_std"] = round(float(np.nanstd(v, ddof=1)), 4)
    test_rows.append(t)

thr = pd.DataFrame(thr_rows)
cv = pd.DataFrame(cv_rows)
te = pd.DataFrame(test_rows)
thr.to_csv(OUT / "oof_thresholds.csv", index=False)
cv.to_csv(OUT / "cv_per_dataset.csv", index=False)
te.to_csv(OUT / "test_per_dataset.csv", index=False)

ep = pd.concat([pd.read_csv(r / "results.csv").assign(run=r.name) for r in fold_runs])
ep = ep.groupby("dataset").best_epoch.agg(["median", "mean", "min", "max"]).reset_index()
ep.to_csv(OUT / "best_epochs.csv", index=False)

# ---- macro summary: mean over datasets, and the spread of THAT MEAN over seeds (and over folds)
#
# Until 2026-11-02 this block printed `cv[..._std_seeds].mean()`, the mean over datasets of each dataset's own
# spread. That is a different quantity and a much larger one, because a macro over 88 datasets averages most of
# the per-dataset wobble away: for cv_final's fold_ens AUPRC it read 0.0130 where the macro's own spread is
# 0.0030, so every error bar in figure 2 was about 4x too long. The per-dataset number still answers a real
# question -- how much one species-modification pair moves between seeds -- so it is kept beside the corrected
# one as `std_over_*_per_pair` rather than dropped. `value` is unchanged.
REPS = dict(single=sorted({seed_of(f) for f in full_runs}), fold_ens=seeds, all_ens=[0])


def macro_spread(df, cols):
    """spread of the MACRO over replicates: take each replicate's macro, then the sd of those.

    Restricted to the datasets every replicate scored, so the macros being compared cover the same set. Returns
    NaN for a single replicate, which is what a one-seed cell should show rather than a zero.
    """
    cols = [c for c in cols if c in df.columns]
    if len(cols) < 2:
        return np.nan
    sub = df[cols].dropna()
    return round(float(np.nanstd(sub.mean().values, ddof=1)), 4) if len(sub) else np.nan


rows = []
for k in METRICS:
    rows.append(dict(split="cv (out-of-fold)", metric=k, value=round(cv[f"cv_{k}"].mean(), 4),
                     std_over_seeds=macro_spread(cv, [f"cv_{k}_s{s}" for s in seeds]),
                     std_over_folds=macro_spread(cv, [f"cv_{k}_f{f}" for f in folds]),
                     std_over_seeds_per_pair=round(cv[f"cv_{k}_std_seeds"].mean(), 4),
                     std_over_folds_per_pair=round(cv[f"cv_{k}_std_folds"].mean(), 4)))
    for name in ("single", "fold_ens", "all_ens"):
        if f"{name}_{k}" not in te:
            continue
        rows.append(dict(split=f"test / {name}", metric=k, value=round(te[f"{name}_{k}"].mean(), 4),
                         std_over_seeds=macro_spread(te, [f"{name}_{k}_s{j}" for j in REPS[name]]),
                         std_over_folds=np.nan,
                         std_over_seeds_per_pair=(round(te[f"{name}_{k}_std"].mean(), 4)
                                                  if f"{name}_{k}_std" in te else np.nan),
                         std_over_folds_per_pair=np.nan))
summ = pd.DataFrame(rows)
summ.to_csv(OUT / "cv_summary.csv", index=False)
print(f"\nmedian best epoch over fold runs: {int(ep['median'].median())}")
pd.set_option("display.width", 200)
print(summ.to_string(index=False))
print(f"\nwritten to {OUT}")
