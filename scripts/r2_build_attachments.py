"""Attachments for the professor's round-2 questions R1, R2 and R9, regenerated from the source tables.

    sbatch scripts/analysis_job.sbatch scripts/r2_build_attachments.py     (or run directly; it stays under 6 GB)

R1  the m6A evidence classes, rebuilt from the per-position assay records instead of the two ad-hoc scripts that
    disagreed by 3,603 sites, plus the 822 human test positives that the "peak only" group absorbed, plus the
    GEO-series accounting that separates real GSE accessions from database names.
R2  the corrected negative-sampling table (the modType field can list several modifications; matching it by
    string equality dropped 10,595 pair-level negatives) and full-versus-capped validation counts per pair.
R9  the three annotation arms on the same 88 test pairs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "figs"))
import bigdata  # noqa: E402

bigdata.guard()
A = ROOT / "manuscript/attachments"

SNT = {"miCLIP", "miCLIP2", "m6A-CLIP-seq", "m6A-CLIP", "m6A-CLIP/IP", "meCLIP", "MAZTER-seq", "DART-seq",
       "m6A-SAC-seq", "m6A-REF-seq", "m6ACE", "m6A-label-seq"}
PEAK = {"m6A-seq", "MeRIP-seq", "m6A-seq with improved protocol", "m6A-seq_with_improved_protocol",
        "m6A-seq2", "Aim-seq"}
XLINK = {"PA-m6A-seq"}
CLASSES = ["single-nucleotide assay", "antibody peak assay only", "PA-m6A-seq only (photo-crosslinking)",
           "no assay recorded"]


def _split(x):
    return {t.strip() for p in str(x).split(";") for t in p.split(",") if t.strip()}


def class_of(tok):
    return (CLASSES[0] if tok & SNT else CLASSES[1] if tok & PEAK else CLASSES[2] if tok & XLINK else CLASSES[3])


def classify(tech):
    """evidence class per row, computed once per DISTINCT tech string.

    Doing it per row builds one Python set per record; at 2.46 M m6A records that alone exceeds the memory this
    process is allowed and pyarrow aborts with std::bad_alloc rather than a MemoryError.
    """
    c = tech if isinstance(tech.dtype, pd.CategoricalDtype) else tech.astype("category")
    lut = np.array([class_of(_split(v)) for v in c.cat.categories], dtype=object)
    codes = c.cat.codes.to_numpy()
    return np.where(codes >= 0, lut[np.where(codes >= 0, codes, 0)], CLASSES[3])


def assay_counts(tech):
    """records carrying each assay token, accumulated over distinct tech strings"""
    c = tech if isinstance(tech.dtype, pd.CategoricalDtype) else tech.astype("category")
    n = np.bincount(c.cat.codes.to_numpy()[c.cat.codes.to_numpy() >= 0], minlength=len(c.cat.categories))
    out = {}
    for i, v in enumerate(c.cat.categories):
        for t in _split(v):
            out[t] = out.get(t, 0) + int(n[i])
    return out


def r1():
    out = A / "R1_m6A_evidence"; out.mkdir(parents=True, exist_ok=True)
    p = bigdata.read_positives(["Assembly", "Chrom", "Pos", "Strand", "modType", "tech", "gse", "n_gse", "n_gsm"])
    mt = p.modType if isinstance(p.modType.dtype, pd.CategoricalDtype) else p.modType.astype("category")
    ok = np.array(["m6A" in {x.strip() for x in str(v).split(";")} for v in mt.cat.categories])
    m = p[ok[np.where(mt.cat.codes.to_numpy() >= 0, mt.cat.codes.to_numpy(), 0)]].copy()
    m["evidence_class"] = classify(m.tech)

    tot = m.evidence_class.value_counts().reindex(CLASSES, fill_value=0)
    pd.DataFrame({"class": CLASSES, "records": tot.values,
                  "share": (tot.values / len(m)).round(5)}).to_csv(out / "m6A_evidence_classes.csv", index=False)
    (m.groupby([m.Assembly.astype(str), "evidence_class"]).size().unstack(fill_value=0)
       .reindex(columns=CLASSES, fill_value=0).to_csv(out / "m6A_evidence_classes_by_assembly.csv"))

    rows = [dict(assay=t, positions=n,
                 kind="single-nucleotide" if t in SNT else "antibody peak" if t in PEAK
                 else "photo-crosslinking" if t in XLINK else "other / not an m6A assay")
            for t, n in assay_counts(m.tech).items()]
    pd.DataFrame(rows).sort_values("positions", ascending=False).to_csv(out / "m6A_assay_counts.csv", index=False)

    # the 822: human m6A TEST positives counted as "peak only" that carry no antibody peak assay
    meta = bigdata.read_meta(["row", "ds", "part", "label", "Chrom", "Pos", "Strand"], ds="hg38__m6A", part=-1)
    meta = meta[meta.label == 1]
    h = m[m.Assembly.astype(str) == "hg38"][["Chrom", "Pos", "Strand", "evidence_class", "tech"]].copy()
    for c in ("Chrom", "Strand"):
        h[c] = h[c].astype(str); meta[c] = meta[c].astype(str)
    j = meta.merge(h.drop_duplicates(["Chrom", "Pos", "Strand"]), on=["Chrom", "Pos", "Strand"], how="left")
    mis = j[j.evidence_class.isin(CLASSES[2:])]
    mis[["row", "Chrom", "Pos", "Strand", "tech", "evidence_class"]].to_csv(
        out / "human_test_positives_counted_as_peak.csv", index=False)
    summ = dict(human_test_positives=len(j),
                single_nucleotide=int((j.evidence_class == CLASSES[0]).sum()),
                antibody_peak=int((j.evidence_class == CLASSES[1]).sum()),
                counted_as_peak_but_not_a_peak_assay=len(mis),
                of_those_PA_m6A_seq=int((mis.evidence_class == CLASSES[2]).sum()),
                of_those_no_assay=int((mis.evidence_class == CLASSES[3]).sum()))

    v = p.gse.astype(str).str.strip()
    one = p.n_gse == 1
    real = one & v.str.match(r"^GSE\d+$")
    geo = dict(positive_records=len(p),
               exactly_one_value_in_the_series_field=int(one.sum()),
               of_those_a_real_GSE_accession=int(real.sum()),
               share_of_all_records_naming_one_GSE=round(float(real.mean()), 4),
               share_previously_reported=round(float(one.mean()), 4),
               no_series_field_at_all=int((p.n_gse == 0).sum()),
               exactly_one_GSM=int((p.n_gsm == 1).sum()),
               share_exactly_one_GSM=round(float((p.n_gsm == 1).mean()), 4))
    nong = v[one & ~real].value_counts().rename_axis("value").reset_index(name="records")
    nong.to_csv(out / "series_field_values_that_are_not_GSE.csv", index=False)
    pd.Series(summ | geo).to_csv(out / "summary.csv", header=False)
    print("R1", summ, geo, sep="\n  ")


def r2():
    out = A / "R2_training_rows"; out.mkdir(parents=True, exist_ok=True)
    meta = bigdata.read_meta(["ds", "part", "label"])
    pairs = set(meta.ds.astype(str).unique())
    n_bench = int((meta.label == 0).sum())
    neg = bigdata.read_negatives(["Assembly", "modType", "negStrategy"])
    ex = bigdata.explode_mods(neg, to_pair_with="Assembly")
    ex = ex[ex.pair.astype(str).isin(pairs)]
    t = pd.crosstab(ex.pair.astype(str), ex.negStrategy.astype(str))
    t.to_csv(out / "negative_strategy_by_pair_corrected.csv")
    multi = int(neg.modType.astype(str).str.contains(";").sum())
    print(f"R2 strategy table total {int(t.values.sum()):,} vs benchmark negatives {n_bench:,} "
          f"(difference {int(t.values.sum()) - n_bench}); multi-modification rows {multi:,}")

    v = meta[meta.part == 2]
    g = v.groupby(v.ds.astype(str)).agg(validation_rows=("label", "size"), validation_positives=("label", "sum"))
    g["rows_used_for_selection"] = np.minimum(g.validation_rows, 20000)
    g["capped"] = g.validation_rows > 20000
    g.to_csv(out / "validation_full_vs_capped.csv")
    print(f"   validation {int(g.validation_rows.sum()):,} full, {int(g.rows_used_for_selection.sum()):,} used "
          f"({100 * g.rows_used_for_selection.sum() / g.validation_rows.sum():.1f}%), {int(g.capped.sum())} pairs capped")


def r9():
    out = A / "R9_annotation_only"; out.mkdir(parents=True, exist_ok=True)
    src = {"sequence only (HiRM-S)": "ablation/cv/_reference", "annotation only": "annot/cv_annotonly",
           "sequence + annotation (HiRM-ST)": "annot/cv_annot"}
    d = {}
    for name, rel in src.items():
        x = pd.read_csv(ROOT / "runs_h/P" / rel / "test_per_dataset.csv").set_index("dataset")
        d[(name, "auprc")] = x.fold_ens_auprc
        d[(name, "auroc")] = x.fold_ens_auroc
    T = pd.DataFrame(d).dropna()
    T.columns = [f"{a} | {b}" for a, b in T.columns]
    T.round(4).to_csv(out / "three_arms_per_pair.csv")
    macro = {k: (T[f"{k} | auprc"].mean(), T[f"{k} | auroc"].mean()) for k in src}
    pd.DataFrame(macro, index=["macro_test_auprc", "macro_test_auroc"]).T.round(4).to_csv(out / "three_arms_macro.csv")
    print("R9 macro:", {k: round(v[0], 4) for k, v in macro.items()}, f"({len(T)} pairs)")


if __name__ == "__main__":
    r1(); r2(); r9()
    print("done")
