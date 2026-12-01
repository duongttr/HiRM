"""Tables for the paper from one or more runs of panrm_train.py.

usage: python summarize.py RUN_DIR [RUN_DIR ...]   (writes summary_*.csv next to one run, or to kfold_<base>/ for several)

Per dataset: test metrics (from results.csv) + AUROC on conserved vs species-specific test positives (each stratum
scored against all test negatives of the dataset). With several runs (K-fold), metrics become mean and std over runs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

runs = [Path(p) for p in sys.argv[1:]]
METRICS = ["test_auroc", "test_auprc", "test_mcc", "test_f1", "test_sn", "test_sp", "test_acc", "testctx_auroc"]

rows = []
for run in runs:
    res = pd.read_csv(run / "results.csv")
    for _, r in res.iterrows():
        f = run / f"pred_{r.dataset}.parquet"
        strat = dict(auroc_conserved=np.nan, auroc_specific=np.nan, n_conserved=0)
        if f.exists():
            p = pd.read_parquet(f)
            if "homolog_other" in p:
                neg = p[p.label == 0]
                for name, pos in (("conserved", p[(p.label == 1) & p.homolog_other]), ("specific", p[(p.label == 1) & ~p.homolog_other])):
                    if len(pos) >= 10 and len(neg):
                        s = pd.concat([pos, neg])
                        strat[f"auroc_{name}"] = roc_auc_score(s.label, s.prob)
                strat["n_conserved"] = int(((p.label == 1) & p.homolog_other).sum())
        rows.append(dict(r) | strat | dict(run=run.name))
df = pd.DataFrame(rows)
cols = METRICS + ["auroc_conserved", "auroc_specific"]
per_ds = df.groupby(["dataset", "assembly", "modification"]).agg(
    **{c: (c, "mean") for c in cols}, **{f"{c}_std": (c, "std") for c in cols if len(runs) > 1},
    test_pos=("test_pos", "first"), test_n=("test_n", "first"), n_conserved=("n_conserved", "first"),
    train_pairs=("train_pairs", "first"), dropped_cross=("train_pairs_dropped", "first"),
    dropped_self=("train_pairs_dropped_self", "first"), best_epoch=("best_epoch", "mean")).reset_index()
per_ds["dropped_cross"] -= per_ds["dropped_self"]
per_ds = per_ds.sort_values(["modification", "test_auroc"], ascending=[True, False])


def group(key):
    g = per_ds.groupby(key)
    out = g[cols].mean()
    out.insert(0, "datasets", g.size())
    out.insert(1, "test_pos", g.test_pos.sum())
    return out.sort_values("test_auroc", ascending=False)


by_mod, by_sp = group("modification"), group("assembly")
big = per_ds.test_pos >= 100
overall = pd.DataFrame({"all 88": per_ds[cols].mean(), ">=100 test pos": per_ds[big][cols].mean(), "<100 test pos": per_ds[~big][cols].mean()}).T
overall.insert(0, "datasets", [len(per_ds), int(big.sum()), int((~big).sum())])
overall.insert(1, "test_pos", [int(per_ds.test_pos.sum()), int(per_ds[big].test_pos.sum()), int(per_ds[~big].test_pos.sum())])
# one run: tables next to it; several runs (K-fold): a kfold_<base> directory beside them, so no single run's tables are overwritten
out = runs[0] if len(runs) == 1 else runs[0].parent / ("kfold_" + runs[0].name.rsplit("_f", 1)[0])
out.mkdir(exist_ok=True)
per_ds.to_csv(out / "summary_per_dataset.csv", index=False)
by_mod.to_csv(out / "summary_by_modification.csv")
by_sp.to_csv(out / "summary_by_species.csv")
overall.to_csv(out / "summary_overall.csv")
pd.set_option("display.width", 200)
show = ["datasets", "test_pos", "test_auroc", "test_auprc", "test_mcc", "testctx_auroc", "auroc_conserved", "auroc_specific"]
print("== overall (macro over datasets)\n", overall[show].round(3).to_string())
print("\n== by modification\n", by_mod[show].round(3).to_string())
print("\n== by species\n", by_sp[show].round(3).to_string())
