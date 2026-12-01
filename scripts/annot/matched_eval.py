"""Score a run twice: on the whole test part, and on the part of it where the annotation cannot cheat.

The annotation-only probe shows that in many pairs the 41 features separate the classes on their own. Part of
that is biology -- dihydrouridine sits at position 16-17 of a tRNA, and `rel_pos_tx` is 0.30 for the positives
of sacCer3__D against 0.53 for its negatives -- and part of it is the draw: when the negative sampler could not
fill the `hard` or `transcript` slot from the positive's own transcript it fell back to a global draw matched
only on the coarse region class, and then a feature that merely names the gene separates the two classes.

The two cases are told apart by where the negative came from, so this re-scores every pair on the subset where
they cannot be confused: all test positives, and only those test negatives whose representative transcript is
the SAME as their matched positive's. On that subset the annotation block cannot gain anything by naming the
gene, the transcript, its biotype or its length, because both classes are inside the same one. What is left is
position within the transcript, which is the biology the spec is after.

usage: python matched_eval.py RUN_DIR [RUN_DIR ...] [--names a,b] [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit                                                     # noqa: E402

PREP = audit.PREP
ANNOT = audit.ANNOT
CACHE = ANNOT / "audit" / "test_neg_same_tx.parquet"


def same_tx_flags():
    """row -> is this test negative inside its matched positive's own representative transcript"""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    neg = pq.read_table(ANNOT / "meta" / "negatives.parquet",
                        columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "negStrategy",
                                 "matchedPositive"]).to_pandas()
    neg["modType"] = neg["modType"].map(lambda s: audit.MERGE.get(s, s))
    m = audit.meta_table()
    m = m[(m.label == 0) & (m.part == -1)]
    out = []
    for assembly, g in m.groupby("Assembly", sort=True, observed=True):
        assembly = str(assembly)
        g = g.assign(**{c: g[c].astype(str) for c in ("Chrom", "Strand", "modType", "ds")}, Assembly=assembly)
        sub = neg[neg.Assembly == assembly]
        if sub.empty:
            continue
        j = g.merge(sub, on=["Assembly", "Chrom", "Pos", "Strand", "modType"], how="inner")
        if j.empty:
            continue
        parts = j.matchedPositive.str.split(":", expand=True)
        tn = audit.rep_tx(assembly, j.Chrom.values, j.Pos.values, j.Strand.values)
        tp = audit.rep_tx(assembly, parts[1].values, parts[2].astype(np.int64).values, parts[3].values)
        out.append(pd.DataFrame(dict(row=j.row.values, same_tx=(tn == tp) & (tn >= 0),
                                     slot=j.negStrategy.str.split(":").str[0].values)))
    df = pd.concat(out, ignore_index=True).drop_duplicates("row")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE, index=False)
    return df


def score(run, flags):
    rows = []
    for p in sorted(Path(run).glob("pred_*.parquet")):
        ds = p.name[len("pred_"):-len(".parquet")]
        t = pd.read_parquet(p).merge(flags, on="row", how="left")
        keep = (t.label == 1) | t.same_tx.fillna(False)
        rec = dict(ds=ds, n=len(t), pos=int((t.label == 1).sum()),
                   auprc=average_precision_score(t.label, t.prob),
                   auroc=roc_auc_score(t.label, t.prob),
                   n_matched=int(keep.sum()), matched_neg=int((keep & (t.label == 0)).sum()))
        sub = t[keep]
        ok = 0 < sub.label.sum() < len(sub)
        rec["auprc_matched"] = average_precision_score(sub.label, sub.prob) if ok else np.nan
        rec["auroc_matched"] = roc_auc_score(sub.label, sub.prob) if ok else np.nan
        rec["same_tx_share"] = round(float(t.loc[t.label == 0, "same_tx"].fillna(False).mean()), 4)
        rows.append(rec)
    return pd.DataFrame(rows).set_index("ds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--names", default="")
    ap.add_argument("--out", default=str(ANNOT / "audit"))
    a = ap.parse_args()
    names = a.names.split(",") if a.names else [Path(r).name for r in a.runs]
    flags = same_tx_flags()
    print(f"test negatives with a transcript call: {len(flags):,}, of which in the positive's own transcript "
          f"{flags.same_tx.mean():.3f}")
    tabs = {n: score(r, flags) for n, r in zip(names, a.runs)}
    base = names[0]
    out = pd.DataFrame(index=tabs[base].index)
    out["pos"] = tabs[base]["pos"]
    out["n"] = tabs[base]["n"]
    out["matched_neg"] = tabs[base]["matched_neg"]
    out["same_tx_share"] = tabs[base]["same_tx_share"]
    for n in names:
        out[f"auprc_{n}"] = tabs[n]["auprc"]
        out[f"auprcM_{n}"] = tabs[n]["auprc_matched"]
    for n in names[1:]:
        out[f"d_{n}"] = out[f"auprc_{n}"] - out[f"auprc_{base}"]
        out[f"dM_{n}"] = out[f"auprcM_{n}"] - out[f"auprcM_{base}"]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(Path(a.out) / "matched_eval.tsv", sep="\t")
    pd.set_option("display.width", 240)
    print(out.round(4).to_string())
    summary = {}
    for n in names:
        summary[n] = dict(macro_auprc=round(float(out[f"auprc_{n}"].mean()), 4),
                          macro_auprc_matched=round(float(out[f"auprcM_{n}"].mean()), 4))
        if n != base:
            d, dm = out[f"d_{n}"], out[f"dM_{n}"]
            summary[n] |= dict(mean_delta=round(float(d.mean()), 4), median_delta=round(float(d.median()), 4),
                               better=f"{int((d > 0).sum())}/{len(d)}",
                               mean_delta_matched=round(float(dm.mean()), 4),
                               better_matched=f"{int((dm > 0).sum())}/{int(dm.notna().sum())}")
    print("\n" + json.dumps(summary, indent=1))
    json.dump(summary, open(Path(a.out) / "matched_eval.json", "w"), indent=1)
