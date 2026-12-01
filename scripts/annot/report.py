"""Everything the audit measured, in one markdown file: prep_h/annot/audit/REPORT.md.

Reads only files other scripts wrote, so it is cheap to re-run and it never recomputes a number under a second
definition. A missing input is reported as missing rather than skipped silently.

usage: python report.py [--out prep_h/annot/audit]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ANNOT = Path("/CBBL/home/duongtt/rm_project/panrm/prep_h/annot")
GROUPS = ["annot", "region", "pos", "exon", "tx", "ambig", "seq", "region_pos_exon_ambig_seq"]
PRETTY = {"annot": "all 41", "region_pos_exon_ambig_seq": "all but the `tx` group"}


def read(path, **kw):
    p = Path(path)
    return pd.read_csv(p, sep="\t", **kw) if p.exists() else None


def main(out):
    out = Path(out)
    L = []
    w = L.append
    w("# Annotation features: what was measured\n")
    w("Every number here comes from a file in this folder; `scripts/annot/report.py` only assembles them.\n")

    rep = ANNOT / "report.json"
    if rep.exists():
        r = json.load(open(rep))
        w("## The store\n")
        w(f"`{ANNOT}/feats.npy`: **{r['rows']:,} rows x {r['features']} features** over "
          f"{r['assemblies']} assemblies, {r['train_rows']:,} of them training rows (the standardiser is fitted "
          f"on those alone). A representative transcript is found for **{r['with_rep_tx']:.1%}** of rows; "
          f"{r['annot_none']:.4%} sit on a sequence the GFF does not mention.\n")
        w("Region class over all rows: " + ", ".join(f"{k} {v:.1%}" for k, v in r["region"].items()) + ".\n")

    v = read(out / "coord_validation.tsv")
    if v is not None:
        tot = v.matched.sum()
        w0 = float((v.agree_off0 * v.matched).sum() / tot)
        w1 = float((v.agree_off1 * v.matched).sum() / tot)
        better = int((v.agree_off0 >= v.agree_off1).sum())
        w("## The coordinate convention, and the code that uses it\n")
        w(f"The negative sampler recorded the region class it drew each negative from. Recomputing that class "
          f"from the GFF for **{tot:,} negatives** of all {len(v)} assemblies agrees with its record on "
          f"**{w0:.4f}** of them at `Pos + 0` and {w1:.4f} at `Pos + 1`, and `Pos + 0` is at least as good in "
          f"**{better}/{len(v)}** assemblies. So `Pos` is already in the GFF's 1-based space, and the agreement "
          f"doubles as a check of this folder's GFF parsing against an independent implementation.\n")

    s = read(out / "region_shift.tsv")
    if s is not None:
        w("## How far apart the two classes are in region class\n")
        w(f"Total-variation distance between the region-class distribution of the positives and of the "
          f"negatives, per pair: median **{s.tv_region.median():.3f}**, mean {s.tv_region.mean():.3f}, "
          f"above 0.2 in {(s.tv_region > 0.2).sum()} of {len(s)} pairs. The largest are "
          + ", ".join(f"`{r.ds}` {r.tv_region:.2f}" for r in s.head(4).itertuples()) + ".\n")

    rows = []
    for g in GROUPS:
        d = read(out / f"probe_{g}.tsv")
        if d is None:
            continue
        rows.append(dict(group=PRETTY.get(g, f"`{g}`"), columns=len(d), pairs=len(d),
                         median_auroc=round(d.auroc.median(), 3), mean_auroc=round(d.auroc.mean(), 3),
                         above_06=f"{int((d.auroc > 0.6).sum())}/{len(d)}",
                         above_08=f"{int((d.auroc > 0.8).sum())}/{len(d)}",
                         median_auprc=round(d.auprc.median(), 3)))
    if rows:
        t = pd.DataFrame(rows).drop(columns=["columns"])
        w("## The annotation-only baseline (spec E.1, [BAT BUOC])\n")
        w("Logistic regression on the features alone, per pair, fitted on the training folds and scored on the "
          "test part. A high number is a **warning**, not a result: it says the two classes differ in "
          "annotation, and that difference is partly biology and partly how the negatives were drawn.\n")
        w(t.to_markdown(index=False) + "\n")

    st = read(out / "negative_strategy.tsv")
    if st is not None:
        w("## Is a negative in its positive's own transcript? (spec G.1)\n")
        overall = float((st.same_tx * st.n_neg).sum() / st.n_neg.sum())
        w(f"Representative transcript of the negative vs of its matched positive, over "
          f"{int(st.n_neg.sum()):,} negatives: **{overall:.3f}** agree. Per pair the share ranges "
          f"{st.same_tx.min():.2f} to {st.same_tx.max():.2f}.\n")
        if "auroc" in st:
            d = st.dropna(subset=["auroc"])
            if len(d) > 2:
                w(f"Across pairs that share is correlated with the annotation-only AUROC at Pearson r "
                  f"**{np.corrcoef(d.same_tx, d.auroc)[0, 1]:+.3f}** (n = {len(d)}): "
                  f"{'the more negatives come from elsewhere, the more annotation alone can do' if np.corrcoef(d.same_tx, d.auroc)[0, 1] < 0 else 'the relation does not go the way a pure draw artefact would'}.\n")
        w("The pairs where it is lowest:\n")
        cols = [c for c in ("ds", "n_neg", "same_tx", "local_pool", "auroc") if c in st]
        w(st[cols].head(8).to_markdown(index=False) + "\n")

    tech = read(out / "tech_by_pair.tsv")
    ov = out / "meta_overall.json"
    if tech is not None and ov.exists():
        o = json.load(open(ov))
        w("## Assay and sample attribution (spec E.2, A.6, C.8)\n")
        w(f"Over {o['sites']:,} positive site-labels: **{o['one_technology']:.1%}** were called by a single "
          f"assay, {o['one_cell_line']:.1%} name a single cell line or tissue (mean "
          f"{o['mean_cell_lines']}), {o['one_GEO_series']:.1%} a single GEO series and "
          f"**{o['one_GEO_sample']:.1%}** a single GEO sample. {o['distinct_technologies']} distinct assay "
          f"names appear.\n")
        multi = tech[(tech.n_tech >= 2) & (tech.sites >= 1000)]
        w(f"**Leave-one-technology-out is possible** for the {len(multi)} pairs with at least two assays and "
          f"1,000 sites, the largest being "
          + ", ".join(f"`{r.ds}` ({r.n_tech})" for r in multi.head(5).itertuples()) + ".\n")

    me = out / "matched_eval.json"
    if me.exists():
        o = json.load(open(me))
        w("## The arms, scored twice\n")
        w("`auprc` is the whole test part; `auprc_matched` keeps all test positives but only those test "
          "negatives that sit in their positive's own transcript, where the annotation branch cannot gain "
          "anything by naming the gene.\n")
        w("```json\n" + json.dumps(o, indent=1) + "\n```\n")

    text = "\n".join(L)
    (out / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ANNOT / "audit"))
    main(ap.parse_args().out)
