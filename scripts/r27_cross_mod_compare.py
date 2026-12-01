"""Professor round 2, question 7 (R27): does the shared model still beat the per-pair models once test positives
that overlap ANOTHER modification's training data are removed?

Deduplication in this project only ever compared the 41 nt core WITHIN one modification (panrm_train.py's dedup()
loops `for mod in MODS`). A test positive of, say, human A-to-I can therefore still have a near-copy among the
TRAINING rows of human m5C, and the shared model saw that row while the per-pair model did not. That is exactly
the asymmetry the professor asks about.

`runs_h/P/cross_mod/cross_mod_overlap.parquet` (written by panrm_train.py --cross_mod_overlap) gives, for every
test positive, `min_mm_other_mod` -- the smallest mismatch over the 41 nt core to a training POSITIVE of a pair
with a different modification -- and `same_coord_other_mod`, whether the same genomic coordinate carries a
training row (positive OR negative) of another modification. A positive is dropped when either applies.

Exactly what this does and does not audit:
  * homology is measured against other modifications' training POSITIVES only. Their training NEGATIVES enter
    only through the exact-coordinate check, not through the 41 nt core. Within one modification the two are
    about equally common (the dedup cache's own counters for these test positives: 3.44 % of positives have a
    homologous training positive in another dataset, 3.82 % a homologous training negative), so widening the
    sources to other modifications' negatives would plausibly raise the excluded share from about 5 % to roughly
    8-10 %. That is an estimate from the within-modification rates, not a measurement.
  * test NEGATIVES were never screened. A test negative close to another modification's training row could help
    the shared model too, and that is not measured here. The audit is one-sided.
  * the sources are the pre-dedup training pair lists (the run needs --no_dedup), slightly larger than what the
    final model actually trained on, so the excluded share is if anything generous.

Every negative is kept: a negative carries no flag, the comparison is paired on the same rows, and dropping
negatives would move the AUPRC baseline of both models for reasons unrelated to the question.

No model is retrained: both already wrote a probability for every test row.

usage: sbatch scripts/analysis_job.sbatch scripts/r27_cross_mod_compare.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bigdata  # noqa: E402

bigdata.guard()

SHARED = ROOT / "runs_h/P/final/hirm2_all_pair_final_f2_s0"
PERPAIR = ROOT / "runs_h/P/ablation/hirm2_none_pair_f2_s0"
OVERLAP = ROOT / "runs_h/P/cross_mod/cross_mod_overlap.parquet"
OUT = ROOT / "manuscript/attachments/Q10_head_controls"      # sits with the other round-2 material
MM = 8


def metrics(d):
    if d.label.nunique() < 2:
        return np.nan, np.nan
    return roc_auc_score(d.label, d.prob), average_precision_score(d.label, d.prob)


def main():
    ov = pd.read_parquet(OVERLAP)
    ov["excluded"] = (ov.min_mm_other_mod <= MM) | ov.same_coord_other_mod
    drop = {ds: set(g.row[g.excluded]) for ds, g in ov.groupby("ds")}

    rows = []
    for f in sorted(SHARED.glob("pred_*.parquet")):
        ds = f.name[len("pred_"):-len(".parquet")]
        pp = PERPAIR / f.name
        if not pp.exists():                      # 2 pairs cannot be fitted on their own
            continue
        a = pd.read_parquet(f, columns=["row", "label", "prob"])
        b = pd.read_parquet(pp, columns=["row", "label", "prob"])
        j = a.merge(b, on="row", suffixes=("_shared", "_pair"))
        assert (j.label_shared == j.label_pair).all(), ds
        j["label"] = j.label_shared
        bad = drop.get(ds, set())
        keep = ~(j.label.values == 1) | ~j.row.isin(bad).values     # drop only the flagged POSITIVES
        r = dict(pair=ds, positives_all=int((j.label == 1).sum()), negatives=int((j.label == 0).sum()),
                 positives_excluded=int(((j.label == 1) & j.row.isin(bad)).sum()))
        r["positives_kept"] = r["positives_all"] - r["positives_excluded"]
        for tag, sub in (("all", j), ("clean", j[keep])):
            for m, col in (("shared", "prob_shared"), ("perpair", "prob_pair")):
                au, ap = metrics(sub.rename(columns={col: "prob"}))
                r[f"auroc_{m}_{tag}"], r[f"auprc_{m}_{tag}"] = au, ap
        rows.append(r)
        print(f"  {ds:28s} kept {r['positives_kept']:>7,}/{r['positives_all']:<7,}", flush=True)

    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    T.round(6).to_csv(OUT / "r27_cross_mod_shared_vs_perpair.csv", index=False)

    print(f"\npairs compared: {len(T)}  (2 of the 88 cannot be fitted per pair)")
    for tag in ("all", "clean"):
        ok = T.dropna(subset=[f"auprc_shared_{tag}", f"auprc_perpair_{tag}"])
        d = ok[f"auprc_shared_{tag}"] - ok[f"auprc_perpair_{tag}"]
        p = wilcoxon(ok[f"auprc_shared_{tag}"], ok[f"auprc_perpair_{tag}"]).pvalue
        print(f"\n[{tag}] n={len(ok)}  macro AUPRC shared {ok[f'auprc_shared_{tag}'].mean():.4f} vs "
              f"per-pair {ok[f'auprc_perpair_{tag}'].mean():.4f}")
        print(f"       paired gain {d.mean():+.4f}  median {d.median():+.4f}  shared better {int((d>0).sum())}/{len(d)}  P {p:.3g}")
    tot_pos, tot_excl = int(T.positives_all.sum()), int(T.positives_excluded.sum())
    print(f"\ntest positives kept {tot_pos-tot_excl:,} of {tot_pos:,} ({100*(tot_pos-tot_excl)/tot_pos:.1f}%); "
          f"pairs keeping at least one positive: {int((T.positives_kept>0).sum())}/{len(T)}")
    worst = T.assign(pct=100*T.positives_excluded/T.positives_all).nlargest(8, "pct")
    print("\nmost affected pairs:")
    print(worst[["pair", "positives_all", "positives_kept", "auprc_shared_clean", "auprc_perpair_clean"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
