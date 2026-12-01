"""m6A-QTL variants against the model: does the allele the model scores as more methylated agree in sign with the
allele the measured m6A-QTL says is more methylated?

Source: Xiong et al. 2021, Nat Genet 53:1156 (doi 10.1038/s41588-021-00890-3), Supplementary Table 2 -- m6A-QTLs
from GTEx/eGTEx brain, lung and muscle/heart, hg38, SNP as chr:pos:ref:alt, `Slope` the effect of the ALT allele
on the m6A peak level.

Design, fixed before any score was looked at:

  unit       a (QTL SNP, m6A site) pair, where the site is a POSITIVE row of hg38__m6A lying inside the QTL's
             peak and within +-100 nt of the SNP -- inside the model's 201 nt field of view. A SNP further away
             cannot change the model's score by construction (the model crops its window), so it is not a test.
  reference  the stored 1001 nt window of the site, from prep_h/seq_1001.npy, the same sequence the model was
             trained on. The base at the SNP's position must equal the QTL's REF allele (complemented on the minus
             strand); a mismatch means a build or coordinate disagreement and the pair is dropped and counted.
  score      delta = logit(ALT window) - logit(REF window), by panrm_train.py --score_seqs on the final HiRM-S.
  test       per SNP (and tissue): the sign of the summed delta over its sites against the sign of `Slope`;
             binomial test against 0.5. Stratified by |delta|, because LD puts many non-causal SNPs in a peak's
             QTL list and the model can only speak for the ones that change the sequence it reads.

usage: python -I scripts/variant_qtl.py build <xiong_suppl.xlsx> <out_dir>
       python -I scripts/variant_qtl.py analyse <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LETTERS = np.array(list("ACGUN"))
COMP = {"A": "U", "C": "G", "G": "C", "U": "A", "T": "A"}
FOV = 100                      # the model's window is 201 nt: +-100 around the centre
SHEETS = {"brain": "TableS2-Brain m6AQTL", "lung": "TableS2-Lung m6AQTL",
          "muscle_heart": "TableS2-Muscle&Heart m6AQTL"}


def refseq_to_chr(acc):
    """NC_000001.11 -> chr1 ... NC_000023 -> chrX, NC_000024 -> chrY; anything else -> None"""
    if not str(acc).startswith("NC_0000"):
        return None
    n = int(str(acc).split(".")[0][3:])
    return {23: "chrX", 24: "chrY"}.get(n, f"chr{n}" if 1 <= n <= 22 else None)


def build(xlsx, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q = []
    for tissue, sh in SHEETS.items():
        t = pd.read_excel(xlsx, sheet_name=sh, header=1)
        t = t.rename(columns={"m6A Peak": "peak"})
        snp = t.SNP.str.split(":", expand=True)
        pk = t.peak.str.split("_", expand=True)
        q.append(pd.DataFrame(dict(tissue=tissue, snp=t.SNP, chrom=snp[0], pos=snp[1].astype(int),
                                   ref=snp[2].str.upper(), alt=snp[3].str.upper(), peak=t.peak,
                                   pk_start=pk[1].astype(int), pk_end=pk[2].astype(int),
                                   slope=t.Slope.astype(float), p_nominal=t.Nominal_P.astype(float),
                                   gene=t.m6A_gene, snp_annot=t.SNP_Annotation)))
    q = pd.concat(q, ignore_index=True)
    q = q[(q.ref.str.len() == 1) & (q.alt.str.len() == 1)]           # SNVs only
    print(f"{len(q):,} QTL (tissue, peak, SNV) records, {q.snp.nunique():,} distinct SNVs")

    m = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "ds", "Chrom", "Pos", "Strand", "label", "part"])
    m = m[(m.ds == "hg38__m6A") & (m.label == 1)].copy()
    m["chrom"] = m.Chrom.astype(str).map(refseq_to_chr)
    m = m.dropna(subset=["chrom"])
    print(f"{len(m):,} hg38 m6A positive sites on chr1-22/X/Y")

    pairs = []
    for c, g in q.groupby("chrom"):
        s = m[m.chrom == c].sort_values("Pos")
        if s.empty:
            continue
        P = s.Pos.to_numpy()
        for r in g.itertuples():
            lo, hi = np.searchsorted(P, r.pos - FOV), np.searchsorted(P, r.pos + FOV, side="right")
            for k in range(lo, hi):
                site = s.iloc[k]
                if not (r.pk_start - 1 <= site.Pos <= r.pk_end + 1):
                    continue
                pairs.append(dict(r._asdict(), row=int(site.row), site_pos=int(site.Pos), strand=site.Strand,
                                  part=int(site.part)))
    p = pd.DataFrame(pairs).drop(columns=["Index"])
    print(f"{len(p):,} (QTL record, site) pairs with the SNV inside the site's field of view and the site in the peak")

    X = np.load(ROOT / "prep_h/seq_1001.npy", mmap_mode="r")
    seq_ref, seq_alt, ok, why = [], [], [], []
    for r in p.itertuples():
        w = LETTERS[X[r.row]]
        off = r.pos - r.site_pos
        idx = 500 + off if r.strand == "+" else 500 - off
        want_ref = r.ref.replace("T", "U") if r.strand == "+" else COMP[r.ref]
        alt = r.alt.replace("T", "U") if r.strand == "+" else COMP[r.alt]
        if w[idx] != want_ref:
            ok.append(False); why.append(f"window has {w[idx]}, QTL REF {want_ref}")
            seq_ref.append(""); seq_alt.append(""); continue
        a = w.copy(); a[idx] = alt
        ok.append(True); why.append(""); seq_ref.append("".join(w)); seq_alt.append("".join(a))
    p["ref_ok"], p["ref_note"] = ok, why
    p["seq_ref"], p["seq_alt"] = seq_ref, seq_alt
    p["offset"] = np.where(p.strand == "+", p.pos - p.site_pos, p.site_pos - p.pos)   # transcript sense
    print(f"REF allele matches the stored window in {p.ref_ok.mean():.1%} of pairs "
          f"({int(p.ref_ok.sum()):,} of {len(p):,})")
    p.drop(columns=["seq_ref", "seq_alt"]).to_parquet(out / "pairs.parquet", index=False)
    g = p[p.ref_ok]
    s = pd.concat([pd.DataFrame(dict(id=g.index.astype(str) + ":ref", dataset="hg38__m6A", seq=g.seq_ref, row=g.row)),
                   pd.DataFrame(dict(id=g.index.astype(str) + ":alt", dataset="hg38__m6A", seq=g.seq_alt, row=g.row))])
    s.to_parquet(out / "to_score.parquet", index=False)
    print(f"wrote {out / 'to_score.parquet'}: {len(s):,} sequences")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])


def analyse(out):
    from scipy.stats import binomtest, spearmanr
    out = Path(out)
    p = pd.read_parquet(out / "pairs.parquet")
    s = pd.read_parquet(out / "to_score_scored.parquet")
    s["pair"] = s.id.str.split(":").str[0].astype(int)
    s["allele"] = s.id.str.split(":").str[1]
    lg = s.pivot_table(index="pair", columns="allele", values="logit")
    p = p[p.ref_ok].copy()
    p["delta"] = (lg["alt"] - lg["ref"]).reindex(p.index).to_numpy()
    p.to_parquet(out / "pairs_scored.parquet", index=False)

    # one record per (SNP, peak): the most significant tissue, so a QTL replicated in three tissues is one test
    per = (p.groupby(["snp", "peak", "tissue"])
             .agg(delta=("delta", "sum"), slope=("slope", "first"), p_nominal=("p_nominal", "first"),
                  n_sites=("row", "size"), min_abs_offset=("offset", lambda o: int(np.abs(o).min())))
             .reset_index().sort_values("p_nominal").drop_duplicates(["snp", "peak"]))
    per["agree"] = np.sign(per.delta) == np.sign(per.slope)
    per.to_csv(out / "per_snp.csv", index=False)
    print(f"{len(per):,} (SNP, peak) tests from {len(p):,} scored (SNP, site) pairs")
    print(f"  |delta| quantiles: " + ", ".join(f"{q:.0%} {np.quantile(np.abs(per.delta), q):.3f}"
                                               for q in (0.25, 0.5, 0.75, 0.9)))
    rho = spearmanr(per.delta, per.slope)
    print(f"  Spearman(delta, slope) = {rho.statistic:+.3f}, P = {rho.pvalue:.2g}")
    print("  sign agreement by |delta| (the model only speaks for SNPs that change what it reads):")
    for lo in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
        g = per[np.abs(per.delta) >= lo]
        if len(g) < 5:
            continue
        bt = binomtest(int(g.agree.sum()), len(g), 0.5)
        print(f"    |delta| >= {lo:<4}  n = {len(g):>4}  agree {g.agree.mean():.1%}  binomial P = {bt.pvalue:.3g}")
    top = per.reindex(per.delta.abs().sort_values(ascending=False).index).head(12)
    print("\n  largest predicted effects:")
    print(top[["snp", "tissue", "delta", "slope", "p_nominal", "n_sites", "min_abs_offset", "agree"]]
          .round(4).to_string(index=False))


if __name__ == "__main__" and sys.argv[1] == "analyse":
    analyse(sys.argv[2])
