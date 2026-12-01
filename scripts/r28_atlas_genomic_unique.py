"""Professor round 2, question 8 (R28): one row per GENOMIC position in the mammalian nanopore atlas.

The atlas analysis (scripts/zeroshot_mammals.py) is transcript-based: positives are (transcript, site) pairs and
negatives are A positions in the SAME transcripts with the same 5-mer that were not called. Isoforms of one gene
share genomic positions, so a position can be counted several times and can even be a positive through one
isoform and a control through another. Measured here: 14.7 % of rows are repeated positions and 5,237 positions
carry both labels.

This script redoes the comparison with each genomic position counted once and every conflicting position
dropped, and replaces the site-level bootstrap with one that resamples GENES, which is what the professor asked
for. Scores are not recomputed: a genomic window is fixed by (chrom, position, strand), so duplicate rows carry
the identical logit and collapsing them keeps the score to within about 1e-3 of a logit: 6.4 % of repeated positions differ by
more than 1e-6 (max 5.9e-4) through AMP nondeterminism, which cannot move an AUROC.

usage: sbatch scripts/analysis_job.sbatch scripts/r28_atlas_genomic_unique.py
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bigdata  # noqa: E402

bigdata.guard()

D = ROOT / "runs_h/variants/zeroshot_mammals"
# cat and sheep were built against Ensembl r110, whose transcript ids are NOT in the current release, so both
# directories are read; with only the current one, those two species map 0.0 % and 0.6 % of transcripts to a gene.
CDNA_DIRS = [ROOT / "data/external/ensembl_cdna_current", ROOT / "data/external/ensembl_r110"]
OUT = ROOT / "manuscript/attachments/Q12-13_external_validation"
NBOOT, SEED, RATIO = 1000, 0, 5.0
UNSEEN = ["cat", "crab-eating macaque", "dog", "sheep"]
SPECIES_FILE = {"cat": "Felis_catus", "crab-eating macaque": "Macaca_fascicularis", "dog": "Canis_lupus_familiaris",
                "sheep": "Ovis_aries_rambouillet", "cow": "Bos_taurus", "rabbit": "Oryctolagus_cuniculus",
                "mouse": "Mus_musculus", "rat": "Rattus_norvegicus", "pig": "Sus_scrofa"}


def strat_auc(g, score, key="kmer"):
    from sklearn.metrics import roc_auc_score
    num = den = 0.0
    for _, s in g.groupby(key, observed=True):
        if s.label.nunique() == 2:
            num += roc_auc_score(s.label, s[score]) * s.label.sum()
            den += s.label.sum()
    return num / den if den else np.nan


def strat_ap(g, score, key="kmer", ratio=RATIO):
    from sklearn.metrics import average_precision_score
    num = den = 0.0
    for _, s in g.groupby(key, observed=True):
        npos = int(s.label.sum()); nneg = len(s) - npos
        if npos and nneg:
            w = np.where(s.label.values == 1, 1.0, ratio * npos / nneg)
            num += average_precision_score(s.label, s[score], sample_weight=w) * npos
            den += npos
    return num / den if den else np.nan


def tx2gene():
    """transcript id (no version) -> gene id, from the Ensembl cDNA headers the build already used"""
    m = {}
    for f in sorted(x for D in CDNA_DIRS for x in D.glob("*.cdna.all.fa.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if line.startswith(">"):
                    t = line[1:].split()[0].split(".")[0]
                    g = re.search(r"gene:(\S+)", line)
                    if g:
                        m[t] = g.group(1).split(".")[0]
    return m


def main():
    d = pd.read_parquet(D / "sites_junctions.parquet")
    w = pd.read_parquet(D / "genomic_windows.parquet").set_index("id")
    d = d[d.id.isin(w.index)].copy()
    d["chrom"] = d.id.map(w.chrom); d["gpos"] = d.id.map(w.gpos); d["strand"] = d.id.map(w.strand)
    d["kmer"] = d.id.map(w.kmer_genomic)
    d["seq"] = d.id.map(w.seq).str[400:601]
    for name, f in [("S_zs", "zsg_to_score_scored_globmod.parquet"),
                    ("ST_zs", "zsg_to_score_scored_globmod_annot.parquet")]:
        p = D / f
        if p.exists():
            d[name] = d.id.map(pd.read_parquet(p).set_index("id").logit)
    have = [c for c in ("S_zs", "ST_zs") if c in d.columns]
    print(f"model columns available: {have}", flush=True)

    g2 = tx2gene()
    d["gene"] = d.tid.astype(str).str.split(".").str[0].map(g2)
    print(f"transcripts mapped to a gene: {d.gene.notna().mean():.3%}", flush=True)

    key = ["species", "chrom", "gpos", "strand"]
    rep, keep = [], []
    for sp, s in d.groupby("species", observed=True):
        gg = s.groupby(key, observed=True)
        agg = gg.agg(n=("label", "size"), npos=("label", "sum")).reset_index()
        conflict = agg[(agg.npos > 0) & (agg.npos < agg.n)][key]
        ck = set(map(tuple, conflict.values))
        mask = np.array([t not in ck for t in zip(s.species, s.chrom, s.gpos, s.strand)])
        sm = s[mask].copy()
        # a position shared by several isoforms gets the SMALLEST junction distance of any of them: if it sits
        # near a junction in one isoform the model's window differs from training there, so "far" must mean far
        # in every isoform. drop_duplicates would otherwise keep whichever row happened to come first.
        for c in ("dist_jx", "dist_end"):
            sm[c] = sm.groupby(key, observed=True)[c].transform("min")
        u = sm.drop_duplicates(key)
        rep.append(dict(species=sp, rows_transcript_level=len(s), distinct_positions=len(agg),
                        repeated_rows=len(s) - len(agg), conflicting_positions=len(conflict),
                        positions_kept=len(u), positives_kept=int(u.label.sum()),
                        controls_kept=int((u.label == 0).sum()),
                        positives_transcript_level=int(s.label.sum()),
                        controls_transcript_level=int((s.label == 0).sum())))
        keep.append(u)
    U = pd.concat(keep, ignore_index=True)
    R = pd.DataFrame(rep)
    print("\n-- collapsing to unique genomic positions --"); print(R.to_string(index=False), flush=True)

    feats = {}
    for h in (10, 25, 50, 100):
        sub = U.seq.str[100 - h:100 + h + 1]
        for b in "ACGU":
            feats[f"{b}_{h}"] = sub.str.count(b) / (2 * h + 1)
        feats[f"GC_{h}"] = feats[f"G_{h}"] + feats[f"C_{h}"]
    F = pd.DataFrame(feats, index=U.index)

    rng = np.random.default_rng(SEED)
    rows = []
    # Both strata, because the project reports the FAR one (sites >= 100 nt from an exon junction and from the
    # transcript ends): the model reads a genomic window, so near a junction the transcript-based site is not the
    # window it was trained on. On "all" the model beats the composition baseline in every species; on "far" it
    # does not, and the paper's 2-of-4-unseen claim is the far stratum. Reporting only "all" would silently
    # replace that claim with a flattering one.
    for sp, stratum in [(sp, st) for sp in UNSEEN for st in ("all", "far")]:
        s = U[U.species == sp].copy()
        if stratum == "far":
            s = s[(s.dist_jx >= 100) & (s.dist_end >= 100)]
        if len(s) < 50 or s.label.nunique() < 2:
            print(f"  {sp}/{stratum}: too few rows ({len(s)})", flush=True); continue
        comp, cname = max((strat_auc(s.assign(x=sg * F.loc[s.index, c]), "x"), ("-" if sg < 0 else "+") + c)
                          for c in F.columns for sg in (1, -1))
        sg = -1 if cname[0] == "-" else 1
        s["comp"] = sg * F.loc[s.index, cname[1:]]
        r = dict(species=sp, stratum=stratum, positives=int(s.label.sum()), controls=int((s.label == 0).sum()),
                 genes=int(s.gene.nunique()), comp_feature=cname,
                 auroc_comp=comp, auprc_comp=strat_ap(s, "comp"))
        for c in have:
            r[f"auroc_{c}"] = strat_auc(s, c); r[f"auprc_{c}"] = strat_ap(s, c)
        # gene-level bootstrap: resample GENES with replacement, keeping every site of a drawn gene
        sg_ = s.dropna(subset=["gene"])
        genes = sg_.gene.unique()
        r["genes_with_id"] = len(genes); r["sites_with_gene_id"] = len(sg_)
        if len(genes) < 2:
            print(f"  {sp}/{stratum}: only {len(genes)} gene ids -- no gene bootstrap", flush=True)
            rows.append(r); continue
        idx = {g: v.index.values for g, v in sg_.groupby("gene", observed=True)}
        boots = {c: [] for c in have + ["comp"]}
        diffs = {c: [] for c in have}
        for _ in range(NBOOT):
            pick = rng.choice(genes, len(genes), replace=True)
            b = sg_.loc[np.concatenate([idx[g] for g in pick])]
            if b.label.nunique() < 2:
                continue
            vals = {c: strat_auc(b, c) for c in have + ["comp"]}
            for c in have + ["comp"]:
                boots[c].append(vals[c])
            for c in have:                      # paired: the difference inside each resample, not two CIs
                diffs[c].append(vals[c] - vals["comp"])
        for c in have + ["comp"]:
            v = np.array([x for x in boots[c] if np.isfinite(x)])
            r[f"gene_ci_lo_{c}"], r[f"gene_ci_hi_{c}"] = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
        for c in have:
            v = np.array([x for x in diffs[c] if np.isfinite(x)])
            if len(v):
                r[f"diff_vs_comp_{c}"] = float(np.mean(v))
                r[f"diff_ci_lo_{c}"], r[f"diff_ci_hi_{c}"] = np.percentile(v, [2.5, 97.5])
                r[f"beats_comp_{c}"] = bool(r[f"diff_ci_lo_{c}"] > 0)
        rows.append(r); print(f"  {sp}/{stratum} done", flush=True)

    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "mammals__genomic_unique_report.csv", index=False)
    T.to_csv(OUT / "mammals__genomic_unique_unseen.csv", index=False)
    with pd.option_context("display.width", 250):
        print("\n-- four unseen mammals, one row per genomic position, gene-level bootstrap, both strata --")
        print(T.round(4).to_string(index=False))
    print(f"\nwrote {OUT/'mammals__genomic_unique_report.csv'} and {OUT/'mammals__genomic_unique_unseen.csv'}")


if __name__ == "__main__":
    main()
