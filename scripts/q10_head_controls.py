"""Professor question 10: do the hierarchical head and cross-modification sharing matter?

Compares the two controls of job 9884 (runs_h/P/ablation, fold 2, seed 0, same data/split/budget as the ablation
arms) with the final model (runs_h/P/ablation/cv/_reference) on the 88 test pairs:
  head_pair_only : shared encoder, one ordinary randomly initialised output head per pair
  permod         : 16 models, one per modification, each pooling that modification's pairs across species
plus the existing arms share_none (one model per pair) and head_glob_only (global head only) for context.
P: paired Wilcoxon over pairs; the two new controls are Holm-corrected as their own family of two.
usage: venvs/panrm/bin/python scripts/q10_head_controls.py OUTDIR
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figs"))
import common  # noqa: E402

A = ROOT / "runs_h/P/ablation"
OUT = Path(sys.argv[1])
ref = pd.read_csv(A / "cv/_reference/test_per_dataset.csv").set_index("dataset")


def runs(pat):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(A / pat / "results.csv")))]).set_index("dataset")


hp, pm = runs("hirm2_all_pair_head_pair_only_f2_s0"), runs("hirm2_all_pair_permod_*_f2_s0")
assert len(hp) == len(pm) == len(ref) == 88 and not pm.index.duplicated().any()
cvarm = {k: pd.read_csv(A / f"cv/{k}/test_per_dataset.csv").set_index("dataset") for k in ("share_none", "head_glob_only")}
D = common.datasets("prep_h").set_index("ds")

rows, per = [], pd.DataFrame({"modification": D["mod"], "positives": D["pos"], "test_positives": ref.test_pos})
for metric in ("auprc", "auroc", "mcc"):
    r = ref[f"fold_ens_{metric}"]
    per[f"final_{metric}"] = r
    arms = {"head_pair_only": hp[f"test_{metric}"], "permod": pm[f"test_{metric}"],
            "share_none": cvarm["share_none"][f"fold_ens_{metric}"],
            "head_glob_only": cvarm["head_glob_only"][f"fold_ens_{metric}"]}
    for k, v in arms.items():
        per[f"{k}_{metric}"] = v
        j = r.index.intersection(v.index)
        d = v[j] - r[j]
        rows.append(dict(metric=metric, arm=k, n=len(j), macro_final=r.mean(), macro_arm=v.mean(),
                         d_macro=v.mean() - r.mean(), d_paired=d.mean(), median_d=d.median(),
                         improved=int((d > 0).sum()), worse=int((d < 0).sum()), p_wilcoxon=wilcoxon(v[j], r[j]).pvalue))
S = pd.DataFrame(rows)
for metric in S.metric.unique():                   # Holm over the two new controls only
    m = S[(S.metric == metric) & S.arm.isin(["head_pair_only", "permod"])].sort_values("p_wilcoxon")
    adj = np.maximum.accumulate(np.minimum(1, m.p_wilcoxon.values * np.arange(len(m), 0, -1)))
    S.loc[m.index, "p_holm_controls"] = adj

per["small"] = per.positives < 1000
rng = np.random.default_rng(0)
ci = []
for k in ("head_pair_only", "permod"):
    d = per[f"{k}_auprc"] - per.final_auprc
    for sub, v in (("all", d), ("<1000 sites", d[per.small]), (">=1000 sites", d[~per.small])):
        b = [rng.choice(v.values, len(v)).mean() for _ in range(10000)]
        ci.append(dict(arm=k, pairs=sub, n=len(v), mean_d_auprc=v.mean(), median_d_auprc=v.median(),
                       ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5)))
    srt = d.sort_values()
    ci.append(dict(arm=k, pairs="all but the 5 most-hurt", n=len(d) - 5, mean_d_auprc=srt.iloc[5:].mean(),
                   median_d_auprc=srt.iloc[5:].median()))
bymod = per.assign(d_head_pair_only=per.head_pair_only_auprc - per.final_auprc,
                   d_permod=per.permod_auprc - per.final_auprc).groupby("modification").agg(
    pairs=("final_auprc", "size"), final=("final_auprc", "mean"), d_head_pair_only=("d_head_pair_only", "mean"),
    d_permod=("d_permod", "mean")).sort_values("d_permod")

OUT.mkdir(parents=True, exist_ok=True)
S.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
pd.DataFrame(ci).round(4).to_csv(OUT / "auprc_by_size_bootstrap.csv", index=False)
bymod.round(4).to_csv(OUT / "auprc_by_modification.csv")
per.round(4).to_csv(OUT / "per_pair.csv", index_label="pair")
print(S[S.metric == "auprc"].round(4).to_string(index=False))
print(pd.DataFrame(ci).round(4).to_string(index=False))
print(bymod.round(3).to_string())
