"""What each of the 41 features looks like, on real sites, decoded back into nucleotides.

Reading a column of log1p'd distances is not the same as seeing one. This prints a feature profile per site for
a set of deliberately contrasting cases -- a 3'UTR m6A just past the stop codon, its CDS counterpart, an
intronic site, a yeast tRNA, a bacterial CDS, an intergenic negative, an antisense site, a site five
transcripts disagree about -- with every value turned back into nt, a fraction, or a class name.

Three conventions make the numbers readable:
  * a `log_*` column is log1p, so the value shown here is expm1 of it, in nt;
  * a `signed_log_*` column keeps the sign of the distance, measured 5' -> 3' along the transcript: positive is
    downstream of the landmark (past the stop codon), negative is upstream;
  * 0 means "not applicable", not "zero distance". The exon geometry (`log_exon_length`, `rel_pos_in_exon`,
    `is_first/last_exon`, `exon_rank_norm`, the two junction distances) is only defined when the site is inside
    an exon OF THE REPRESENTATIVE TRANSCRIPT, and `rel_pos_tx` falls back to 0.5. `log_exon_length == 0` is the
    reliable flag for that case, since a real exon is at least 1 nt and log1p(1) = 0.69.

usage: python examples.py [--ds hg38__m6A]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annot_features import IDX, NAMES                                 # noqa: E402

PREP = Path("/CBBL/home/duongtt/rm_project/panrm/prep_h")
ONEHOT = {"region": [n for n in NAMES if n.startswith("region_") and n != "region_entropy"],
          "biotype": [n for n in NAMES if n.startswith("biotype_")],
          "annot_quality": ["annot_full", "annot_gene_only", "annot_none"]}


def decode(name, v):
    if name.startswith(("log_dist", "log_exon", "log_tx")):
        return f"{np.expm1(v):,.0f} nt"
    if name == "log_n_exons":
        return f"{np.expm1(v):.0f} exon"
    if name == "log_n_tx_covering":
        return f"{np.expm1(v):.0f} tx"
    if name.startswith("signed_log"):
        return f"{np.sign(v) * np.expm1(abs(v)):+,.0f} nt"
    if name.startswith(("rel_", "gc_")) or name in ("exon_rank_norm", "region_entropy"):
        return f"{v:.3f}"
    return f"{v:.0f}"


def main(main_ds):
    A = np.load(PREP / "annot" / "feats.npy", mmap_mode="r")
    m = pq.read_table(PREP / "meta.parquet",
                      columns=["row", "ds", "label", "Chrom", "Pos", "Strand"]).to_pandas()
    m["ds"] = m.ds.astype(str)

    def find(ds, label, cond, cap=600_000):
        g = m[(m.ds == ds) & (m.label == label)]
        rows = np.sort(g.row.values[:cap])
        if not len(rows):
            return None
        f = np.asarray(A[rows])
        hit = np.flatnonzero(cond(f))
        return int(rows[hit[0]]) if len(hit) else None

    cases = [
        ("3'UTR, past stop", main_ds, 1, lambda f: (f[:, IDX["region_3UTR"]] > 0)
         & (f[:, IDX["has_rep_tx"]] > 0) & (f[:, IDX["signed_log_dist_stop"]] > 3)
         & (f[:, IDX["signed_log_dist_stop"]] < 4)),
        ("CDS negative", main_ds, 0, lambda f: (f[:, IDX["region_CDS"]] > 0)
         & (f[:, IDX["is_last_exon"]] == 0) & (f[:, IDX["log_n_exons"]] > 2)),
        ("5'UTR", main_ds, 1, lambda f: (f[:, IDX["region_5UTR"]] > 0) & (f[:, IDX["has_rep_tx"]] > 0)),
        ("intronic", main_ds, 1, lambda f: (f[:, IDX["region_intron"]] > 0) & (f[:, IDX["has_rep_tx"]] > 0)),
        ("isoform-ambiguous", main_ds, 1, lambda f: f[:, IDX["region_entropy"]] > 0.6),
        ("42 transcripts", main_ds, 1, lambda f: np.expm1(f[:, IDX["log_n_tx_covering"]]) > 40),
        ("antisense", main_ds, 1, lambda f: f[:, IDX["region_antisense"]] > 0),
        ("intergenic", main_ds, 0, lambda f: f[:, IDX["region_intergenic"]] > 0),
        ("yeast tRNA (D)", "sacCer3__D", 1, lambda f: (f[:, IDX["region_ncRNA_exon"]] > 0)
         & (f[:, IDX["is_single_exon"]] > 0)),
        # prokaryote, where the GFF has no UTR to speak of so annot_quality is `gene_only`. Not a CDS site:
        # all 145 D positives of E. coli are in ncRNA_exon, because dihydrouridine is a tRNA modification.
        ("E. coli tRNA (D)", "ASM584v2__D", 1, lambda f: f[:, IDX["region_ncRNA_exon"]] > 0),
    ]
    picked = {}
    for name, ds, lab, cond in cases:
        r = find(ds, lab, cond)
        if r is not None:
            picked[name] = r
    print(f"{'case':20s} {'row':>9s}  locus")
    for name, r in picked.items():
        s = m[m.row == r].iloc[0]
        print(f"{name:20s} {r:9d}  {s.Chrom}:{s.Pos}{s.Strand}  {s.ds}  "
              f"{'positive' if s.label == 1 else 'negative'}")
    F = {k: np.asarray(A[r]) for k, r in picked.items()}
    flat = sum(ONEHOT.values(), [])
    hdr = f"{'feature':28s} " + "".join(f"{k:>20s}" for k in picked)
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for name in NAMES:
        if name in flat:
            continue
        print(f"{name:28s} " + "".join(f"{decode(name, F[k][IDX[name]]):>20s}" for k in picked))
    for grp, cols in ONEHOT.items():
        print(f"{'[' + grp + ']':28s} " + "".join(
            f"{([c.split('_', 1)[1] for c in cols if F[k][IDX[c]] > 0.5] or ['-'])[0]:>20s}" for k in picked))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="hg38__m6A")
    main(ap.parse_args().ds)
