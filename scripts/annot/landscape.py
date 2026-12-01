"""Two landscape tables for figure 2, written once so the panels only have to read them.

**evidence_by_pair.tsv** -- what kind of evidence each of the 88 pairs rests on. The question is not rhetorical:
the 16 modifications do not rest on the same kind of data at all, and that bears on how any per-modification
number in the paper should be read. A site's `supportList` names its sources, and they fall into five kinds:

    assay + series     a GEO series AND an assay name          m6A, m5C, Um, m1A
    assay, no series   an assay name but no study id           ac4C and m7G, whose atlases do not carry one
    editing database   FairBase, DARNED, RADAR, REDIportal     inosine, 99.8 % of it
    snoRNA database    snOPY, snoRNABase, Yeast-snoRNADataBase  part of Y and of the four Nm modifications
    Modomics curation  the classical biochemical literature    D, m2G, m5U, m2,2G, m1G, ~100 % of each

A site may carry several; the strongest wins, in that order. The last two are not weaker evidence -- a
Modomics position is usually better established than a peak call -- but they are not transcriptome-wide
measurements, so a pair built from them has tens to hundreds of sites in a handful of tRNA genes, which is
exactly the shape of the pairs this project reports near-1.0 AUPRC on.

**landscape_by_mod.tsv** -- where the positives of each modification sit, from the 41 annotation features. The
region shares separate the two worlds cleanly (ac4C 75 % CDS, m1G 99 % ncRNA exon), and for the ncRNA-resident
modifications the median position along the transcript recovers the textbook position number: m5U at 0.736 of
a 76 nt tRNA is position ~54, the T-loop ribothymidine; D at 0.254 is the D-loop; m1G at 0.113 is m1G9.

usage: python landscape.py [--prep prep_h] [--out prep_h/annot/audit]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annot_features import IDX                                       # noqa: E402

MERGE = {"A-I": "I"}
# Ordered strongest-identified to least, which is the order the stacked bar reads in.
KINDS = ["assay + series", "assay, no series", "publication only", "editing database", "snoRNA database",
         "Modomics curation", "unrecorded"]
EDIT_DB = ("fairbase", "darned", "radar", "rediportal")
CLASSES = ["CDS", "5UTR", "3UTR", "ncRNA_exon", "intron", "antisense", "intergenic"]


def has_assay_name(tech):
    """is there an ASSAY in the tech field, as opposed to only the software that called the sites?

    extract_meta.py puts Pseudo-Atlas's `Software` in the same column, prefixed `software:`, because knowing
    which caller produced a site is worth keeping. It is not an assay, and counting it as one put 7,366 of Y's
    15,888 site-labels -- 46 % of the row -- in "assay, no series" when their only other identifier is a
    snoRNA database or a MODOMICS token. Found by re-classifying the raw JSON over the whole source file and
    diffing cell by cell against this table; it was the only one of 112 cells that disagreed.
    """
    return any(t and not t.startswith("software:") for t in str(tech or "").split(";"))


def kind_of(tokens, has_assay, has_pmid):
    """the strongest evidence a site carries.

    Precedence, not the order of KINDS: a study id beats an assay name beats a named source database beats a
    Modomics token beats a bare PMID. A PMID comes almost last because nearly every record has one -- it is
    only the LABEL when nothing else identifies where the site came from, which is the m7G-Hub case.
    """
    low = [t.lower() for t in tokens]
    if any(t.startswith("gse") for t in low):
        return "assay + series"                          # a series is a series, assay named or not
    if has_assay:
        return "assay, no series"
    if any(any(e in t for e in EDIT_DB) for t in low):
        return "editing database"
    if any("sno" in t for t in low):
        return "snoRNA database"
    if any("modomic" in t for t in low):
        return "Modomics curation"
    if has_pmid:
        return "publication only"
    return "unrecorded"


def evidence(prep, annot, out):
    pairs = {tuple(d.split("__", 1)) for d in
             pd.read_csv(Path(prep) / "homology_per_dataset.tsv", sep="\t")["ds"]}
    pf = pq.ParquetFile(Path(annot) / "meta" / "positives.parquet")
    c = Counter()
    for b in pf.iter_batches(batch_size=200_000, columns=["Assembly", "modType", "gse", "tech", "n_pmid"]):
        d = b.to_pydict()
        for a, mt, gse, tech, npm in zip(d["Assembly"], d["modType"], d["gse"], d["tech"], d["n_pmid"]):
            toks = [x for x in str(gse or "").split(";") if x]
            k = kind_of(toks, has_assay_name(tech), bool(npm))
            for lab in {MERGE.get(x, x) for x in str(mt).split(";")}:
                if (a, lab) in pairs:
                    c[(f"{a}__{lab}", k)] += 1
    rows = []
    for ds in sorted({k[0] for k in c}):
        n = sum(c[(ds, k)] for k in KINDS)
        rows.append(dict(ds=ds, assembly=ds.split("__")[0], mod=ds.split("__")[1], sites=n,
                         **{k: c[(ds, k)] for k in KINDS}))
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "evidence_by_pair.tsv", sep="\t", index=False)
    g = df.groupby("mod")[["sites"] + KINDS].sum()
    share = g[KINDS].div(g[KINDS].sum(axis=1), axis=0)
    print("share of positive site-labels by evidence kind, per modification:")
    print(pd.concat([g[["sites"]], share.round(3)], axis=1).sort_values("sites", ascending=False).to_string())
    dom = df.set_index("ds")[KINDS].idxmax(axis=1)
    print("\npairs by dominant kind: " + ", ".join(f"{k} {int((dom == k).sum())}" for k in KINDS
                                                   if (dom == k).any()))
    return df


def landscape(prep, annot, out):
    A = np.load(Path(annot) / "feats.npy", mmap_mode="r")
    m = pq.read_table(Path(prep) / "meta.parquet", columns=["row", "modType", "label"]).to_pandas()
    m["modType"] = m.modType.astype(str)
    m = m[m.label == 1]
    rows = []
    for mod, g in m.groupby("modType"):
        r = np.sort(g.row.values)
        step = max(1, len(r) // 200_000)                  # 200k rows is far past what these means need
        f = np.asarray(A[r[::step]])
        rec = dict(mod=mod, positives=len(g), sampled=len(f))
        for c in CLASSES:
            rec[c] = float(f[:, IDX[f"region_{c}"]].mean())
        # The seven region classes are only assigned where the site's sequence is in the GFF at all; without
        # this eighth share a stacked bar stops short of 100 % and says nothing about why. At most 1.1 % of a
        # row (ac4C, whose rice scaffolds are the gap), but a bar that silently does not close is worse than a
        # sliver that explains itself.
        rec["no_annotation"] = float(f[:, IDX["annot_none"]].mean())
        ex = f[:, IDX["has_rep_tx"]] > 0
        ds = f[:, IDX["signed_log_dist_stop"]]
        nz = ds[ds != 0]
        rec["rel_pos_median"] = float(np.median(f[ex, IDX["rel_pos_tx"]])) if ex.any() else np.nan
        rec["rel_pos_iqr"] = float(np.subtract(*np.percentile(f[ex, IDX["rel_pos_tx"]], [75, 25]))) \
            if ex.any() else np.nan
        rec["tx_len_median"] = float(np.expm1(np.median(f[ex, IDX["log_tx_length"]]))) if ex.any() else np.nan
        rec["frac_past_stop"] = float((ds > 0).mean())
        rec["nt_from_stop_median"] = float(np.sign(np.median(nz)) * np.expm1(abs(np.median(nz)))) \
            if len(nz) else np.nan
        rec["gc_201"] = float(f[:, IDX["gc_201"]].mean())
        rec["single_exon"] = float(f[:, IDX["is_single_exon"]].mean())
        # The position along a tRNA, over the sites that ARE in one -- selected by the biotype feature, not by
        # a length window, which let 107 nt snoRNAs in and put Cm at 62 instead of at 32. Reported for every
        # modification, with the share of its positives the number is computed over, because for m7G and m5C
        # that share is 2 % and 0.5 % and the number would otherwise read as a property of the whole row.
        tr = (f[:, IDX["biotype_tRNA"]] > 0) & (f[:, IDX["region_ncRNA_exon"]] > 0) & ex
        rec["tRNA_share"] = float(tr.mean())
        rec["tRNA_n"] = int(tr.sum())
        if tr.sum():
            tl = np.expm1(f[tr, IDX["log_tx_length"]])
            pos = f[tr, IDX["rel_pos_tx"]] * (tl - 1) + 1
            rec["tRNA_len"] = float(np.median(tl))
            rec["tRNA_pos"] = float(np.median(pos))
            rec["tRNA_iqr"] = float(np.subtract(*np.percentile(pos, [75, 25]))) if tr.sum() > 3 else np.nan
        else:
            rec["tRNA_len"] = rec["tRNA_pos"] = rec["tRNA_iqr"] = np.nan
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("mod")
    df.to_csv(Path(out) / "landscape_by_mod.tsv", sep="\t")
    pd.set_option("display.width", 230)
    print("\nposition along a tRNA, over the sites that are in one (textbook: m1G9, m2G10, Gm18, D16-20,")
    print("m2,2G26, Cm32, Y38-39, m7G46, m5C48-50, m5U54, m1A58, I34):")
    print(df[["positives", "tRNA_n", "tRNA_share", "tRNA_len", "tRNA_pos", "tRNA_iqr"]]
          .sort_values("tRNA_n", ascending=False).round(2).to_string())
    print("\nwhere the positives of each modification sit:")
    print(df.sort_values("positives", ascending=False).round(3).to_string())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="/CBBL/home/duongtt/rm_project/panrm/prep_h")
    ap.add_argument("--annot", default="/CBBL/home/duongtt/rm_project/panrm/prep_h/annot")
    ap.add_argument("--out", default="/CBBL/home/duongtt/rm_project/panrm/prep_h/annot/audit")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    evidence(a.prep, a.annot, a.out)
    landscape(a.prep, a.annot, a.out)
