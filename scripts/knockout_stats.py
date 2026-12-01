"""Paired statistics for the head-component knock-out (scripts/panrm_train.py --knockout): per configuration,
macro test AUPRC/AUROC/MCC, the paired change against the full head over the same pairs, the number of pairs that
lose, and a two-sided Wilcoxon signed-rank test, Holm-corrected over the five knock-outs.

usage: python -I scripts/knockout_stats.py runs_h/P/knockout/hirm_s [runs_h/P/knockout/hirm_st ...]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


for d in sys.argv[1:]:
    t = pd.read_csv(f"{d}/knockout.csv")
    full = t[t.knockout == "full"].set_index("dataset")
    rows = []
    for k, g in t[t.knockout != "full"].groupby("knockout", sort=False):
        g = g.set_index("dataset")
        dd = (g.test_auprc - full.test_auprc.reindex(g.index)).dropna()
        rows.append(dict(knockout=k, auprc=g.test_auprc.mean(), auroc=g.test_auroc.mean(), mcc=g.test_mcc.mean(),
                         delta=dd.mean(), lose=int((dd < 0).sum()), n=len(dd), p=wilcoxon(dd).pvalue))
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    print(d, f"full AUPRC {full.test_auprc.mean():.4f} AUROC {full.test_auroc.mean():.4f} MCC {full.test_mcc.mean():.4f}")
    print(r.round(4).to_string(index=False))
    r.to_csv(f"{d}/knockout_stats.csv", index=False)
