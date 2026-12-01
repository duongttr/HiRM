"""Leave-one-species-out, scored the only way that holds everything but the species fixed.

Every `--holdout <assembly>` run trains on all 88 species-modification pairs EXCEPT that assembly's, and then
scores all 88. So each pair p is scored twice over the sweep, by models that differ in one thing:

  zero-shot     the run where p's own species was removed. p contributed exactly 0 training windows
                (`train_pairs == 0` in results.csv, checked below), and p's species row and dataset row of the
                four-level head never received a gradient -- they are still at their zero initialisation. What
                scores p is the encoder plus the global and modification levels.
  in-training   the 26 runs where somebody ELSE's species was removed. Same architecture, same fold, same test
                rows, and the same training-set size to within one species.

The 26 in-training values are replicates of one quantity, so this is the rare comparison that carries its own
noise floor: sd over the 26 is 0.023 AUPRC at the median pair, and the per-pair error bar in figure 4b is that
and not a seed spread.

**Homology.** A test positive of p can have a homolog among another dataset's TRAINING positives (same
modification, another dataset, within `--dedup_max_mismatch` over the 41 nt core, measured before dedup). That flag
is `homolog[p]` in the dedup cache of the run that held p's species out (`dedup_..._holdout-<asm>_..._f2_88ds.pt`),
and it is read from there for all three regimes, so the clean positive set of a pair is identical across them.
**Fixed 2026-11-16:** until then the flag was read from the `homolog_other` column of pred_*.parquet, which on the
homology split holds `conserved` (the site's homology GROUP spans 2+ species) and not this flag -- groups go whole
to one partition, so those homologs mostly sit in the test partition, and human m6A lost 171,110 of 209,510
positives instead of 7,339. Backup of the old script: zeroshot.py.bak_conservedflag. For a held-out species it is the only route by
which a labelled site resembling the test site reached training at all, so a zero-shot score taken over all
positives is not separable from it: retention correlates with the per-pair leak share at Spearman +0.47.
Every quantity here is therefore computed twice -- over all test positives, and over the non-homologous ones
only (all negatives kept both times, since a negative has no such flag). The median pair keeps 52 % of its
positives; 5 of the 88 keep none and drop out of the clean columns.

Stratifying by PAIR instead (keeping only pairs whose leak share is under 1 %) is the wrong control and was
tried first: it selects 25 unusually hard pairs and reports retention 0.73 against 0.87, which reads as a
collapse that is really a change of subject. Restricting the POSITIVES inside every pair moves it 0.865 -> 0.815.

Also written: the per-pair baseline (`--share none`, one model per pair, same fold), recomputed on the same two
positive sets, so figure 4a's three regimes are scored on identical rows.

usage: python scripts/zeroshot.py [--runs runs_h/P] [--out runs_h/P/holdout/zeroshot.csv]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def metrics(y, p, thr):
    """the figure's six, or NaN where a single-class subset makes one undefined"""
    out = {}
    if y.sum() == 0 or y.sum() == len(y):
        return {k: np.nan for k in ("auroc", "auprc", "mcc", "f1", "sn", "sp")}
    out["auroc"] = roc_auc_score(y, p)
    out["auprc"] = average_precision_score(y, p)
    c = (p >= thr).astype(np.int8)
    out["mcc"] = matthews_corrcoef(y, c)
    out["f1"] = f1_score(y, c, zero_division=0)
    out["sn"] = float(c[y == 1].mean())
    out["sp"] = float(1 - c[y == 0].mean())
    return out


FLAGS = {}          # pair -> Series(row -> True if a pre-dedup training homolog exists in another dataset)


def load_flags(runs):
    """the dedup cache of each hold-out run, for the pairs that run held out"""
    import torch
    for f in sorted(glob.glob(os.path.join(ROOT, runs, "holdout", "dedup_hirm2_all_pair_holdout-*_f2_88ds.pt"))):
        c = torch.load(f, weights_only=False)
        for d in c["sig"]["holdout"]:
            h = c["homolog"][d]
            FLAGS[d] = pd.Series(h.homolog_other.values.astype(bool), index=h.row.values)
    print(f"homolog flags for {len(FLAGS)} pairs from the hold-out dedup caches", flush=True)


def score_file(f, thr, pair):
    """(all-positive metrics, non-homologous-positive metrics, counts) for one pred_<pair>.parquet"""
    d = pd.read_parquet(f, columns=["row", "label", "prob"])
    y, p = d.label.values.astype(np.int8), d.prob.values
    h = d.row.map(FLAGS[pair]).fillna(False).astype(bool).values
    keep = (y == 0) | ~h                      # every negative, only positives with no homolog elsewhere
    a = metrics(y, p, thr)
    c = metrics(y[keep], p[keep], thr)
    return a, c, dict(n=len(y), pos=int((y == 1).sum()), pos_clean=int(((y == 1) & ~h).sum()))


def pairs_of(run_dir):
    """pred_<pair>.parquet only -- the `_x<donor>` files are the cross-head sweep, scored elsewhere"""
    for f in sorted(glob.glob(os.path.join(run_dir, "pred_*.parquet"))):
        base = os.path.basename(f)[len("pred_"):-len(".parquet")]
        if "_x" in base and base.split("_x")[-1].count("__"):
            continue
        yield base, f


def main(runs, out):
    load_flags(runs)
    rows = []
    run_dirs = sorted(glob.glob(os.path.join(ROOT, runs, "holdout", "hirm2_all_pair_holdout-*/")))
    if not run_dirs:
        raise SystemExit(f"no holdout runs under {runs}/holdout")
    for i, rdir in enumerate(run_dirs):
        held = re.search(r"holdout-(.+?)_holdout-", rdir).group(1)
        res = pd.read_csv(os.path.join(rdir, "results.csv"))
        res = res[res.head_from == res.dataset].set_index("dataset")
        for pair, f in pairs_of(rdir):
            held_out = res.assembly.get(pair) == held
            if held_out:
                # The threshold results.csv records for a held-out pair was tuned on that pair's OWN validation
                # labels, i.e. on labels of the species the run claims never to have seen (fixed 2026-11-16).
                # Label-free instead: the median threshold of the pairs of the same modification that this run
                # trained on; 0.5 when the modification has no other pair (m7G, m1G, m5U).
                sib = res[(res.modification == res.modification.get(pair)) & (res.assembly != held)].threshold
                thr = float(sib.median()) if len(sib.dropna()) else 0.5
            else:
                thr = float(res.threshold.get(pair, 0.5))
            a, c, n = score_file(f, thr, pair)
            if held_out and res.train_pairs.get(pair, -1) != 0:
                raise SystemExit(f"{pair} is held out in {held} but train_pairs is "
                                 f"{res.train_pairs.get(pair)}, not 0 -- the sweep is not what this assumes")
            rows.append(dict(run=held, dataset=pair, is_held=bool(held_out), **n,
                             **{f"{k}_all": v for k, v in a.items()},
                             **{f"{k}_clean": v for k, v in c.items()}))
        print(f"[{i + 1}/{len(run_dirs)}] {held}", flush=True)

    # the per-pair baseline, on the same rows. One model per pair, same fold, no sharing.
    pp = os.path.join(ROOT, runs, "ablation", "hirm2_none_pair_f2_s0")
    if os.path.isdir(pp):
        res = pd.read_csv(os.path.join(pp, "results.csv")).set_index("dataset")
        for pair, f in pairs_of(pp):
            a, c, n = score_file(f, float(res.threshold.get(pair, 0.5)), pair)
            rows.append(dict(run="__perpair__", dataset=pair, is_held=False, **n,
                             **{f"{k}_all": v for k, v in a.items()},
                             **{f"{k}_clean": v for k, v in c.items()}))
        print("[per-pair] done", flush=True)
    else:
        print(f"  no per-pair cell at {pp}: figure 4a's third regime will be missing")

    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.join(ROOT, out)), exist_ok=True)
    d.to_csv(os.path.join(ROOT, out), index=False)
    print(f"wrote {out}: {len(d)} rows, {d.dataset.nunique()} pairs, "
          f"{d[d.is_held].dataset.nunique()} of them held out at least once")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_h/P")
    ap.add_argument("--out", default="runs_h/P/holdout/zeroshot.csv")
    a = ap.parse_args()
    sys.exit(main(a.runs, a.out))
