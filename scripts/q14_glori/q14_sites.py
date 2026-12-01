"""Professor question 14: the GLORI HEK293T test set with measured negatives, built from the all-A GLORI-tools run.

Definitions (fixed before any model was scored):
  * positive  = a site called in BOTH published GLORI replicates (GSM6432590 / GSM6432591, the authors'
                *.totalm6A.FDR.csv: A+G >= 15, A count >= 5, A rate >= 0.1, FDR < 0.005), that our rep1 all-A run
                also covers with A+G >= MIN_COV.
  * negative  = an A that our rep1 all-A run covers with A+G >= MIN_COV, whose A rate (reads still reading A after
                deamination, i.e. NOT converted to G) is <= NEG_MAX_RATE, and that neither replicate called.
                In GLORI an unmodified A is converted and reads as G; m6A resists and reads as A, so a negative is a
                well-covered, CONVERTED A.
  * everything else (intermediate A rate, called in one replicate only) is left out.
  * only sites inside an annotated gene are kept: genes are the unit of the per-gene metric and of the bootstrap.
    The gene is assigned here from the GRCh38.p13 / RefSeq 109 GTF (scripts/q14_glori/q14_genes.py), NOT from
    GLORI-tools' Gene column, which its call-every-A mode leaves empty on every row.
Exclusions against HiRM's data (prep_h): (a) the exact position (chrom, pos, strand) appears in ANY hg38 row of
prep_h, of any modification, partition or label; (b) [GPU step, q14_homolog.py] the 41-nt core is within 8
mismatches of any m6A train/validation row (any species, positive or negative) -- the paper's dedup rule.

usage: python -I q14_sites.py check_windows      # our window extraction == prep_h's stored windows
       python -I q14_sites.py published          # positives table + centre-base check (needs no GLORI run)
       python -I q14_sites.py build ALLA_DIR      # candidates.parquet + windows.npy from the all-A table
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("/CBBL/home/duongtt/rm_project/panrm")
W = Path(os.environ.get("Q14_W", P / "runs_h/q14_glori"))  # Q14_W: test dirs only
REF = W / "ref"
LAB = Path("/CBBL/home/duongtt/rm_project/nanoporeRM/datasets/hek293t_m6a_v1/labels_src")
PUB = {"rep1": LAB / "GSM6432590_293T-mRNA-1_35bp_m2.totalm6A.FDR.csv.gz",
       "rep2": LAB / "GSM6432591_293T-mRNA-2_35bp_m2.totalm6A.FDR.csv.gz"}
ASM_REPORT = Path("/CBBL/home/duongtt/rm_project/nanoporeRM/data/glori_ref/asm.txt")
MIN_COV, NEG_MAX_RATE = 20, 0.05
HALF = 500
CODE = np.full(256, 4, np.int8)
for _i, _c in enumerate("ACGT"):
    CODE[ord(_c)] = _i
    CODE[ord(_c.lower())] = _i
COMP = str.maketrans("ACGTacgtN", "TGCAtgcaN")


class Fasta:
    """minimal faidx reader (samtools .fai next to the file); out-of-range is padded with N"""
    def __init__(self, path):
        self.f = open(path, "rb")
        self.idx = {}
        for line in open(str(path) + ".fai"):
            name, ln, off, lb, lw = line.split("\t")[:5]
            self.idx[name] = (int(ln), int(off), int(lb), int(lw))

    def fetch(self, name, start, end):          # 0-based half-open
        ln, off, lb, lw = self.idx[name]
        s, e = max(start, 0), min(end, ln)
        if e <= s:
            return "N" * (end - start)
        a = off + (s // lb) * lw + s % lb
        b = off + ((e - 1) // lb) * lw + (e - 1) % lb + 1
        self.f.seek(a)
        seq = self.f.read(b - a).replace(b"\n", b"").replace(b"\r", b"").decode().upper()
        return "N" * (s - start) + seq + "N" * (end - e)


def ucsc_to_refseq():
    m = {}
    for line in open(ASM_REPORT):
        if line.startswith("#"):
            continue
        c = line.rstrip("\n").split("\t")
        if c[6] != "na" and c[9] != "na":
            m[c[9]] = c[6]
    return m


def windows(fa, chrom, pos, strand):
    """1001-nt windows centred on 1-based `pos`, read 5'->3' on `strand`, as int8 A0 C1 G2 T/U3 N4"""
    out = np.full((len(pos), 2 * HALF + 1), 4, np.int8)
    for i, (c, p, s) in enumerate(zip(chrom, pos, strand)):
        seq = fa.fetch(c, int(p) - 1 - HALF, int(p) + HALF)
        if s == "-":
            seq = seq.translate(COMP)[::-1]
        out[i] = CODE[np.frombuffer(seq.encode(), np.uint8)]
    return out


def check_windows(n=3000):
    """our extraction against prep_h's stored hg38 windows: must be identical, or Pos/strand handling is wrong"""
    meta = pd.read_parquet(P / "prep_h/meta.parquet", columns=["row", "Assembly", "Chrom", "Pos", "Strand"],
                           filters=[("Assembly", "==", "hg38")])
    m = meta.sample(n, random_state=0).sort_values("row")
    X = np.load(P / "prep_h/seq_1001.npy", mmap_mode="r")
    fa = Fasta(REF / "grch38_p14.fna")
    m = m[m.Chrom.astype(str).isin(fa.idx)]
    mine = windows(fa, m.Chrom.astype(str).values, m.Pos.values, m.Strand.astype(str).values)
    ref = np.asarray(X[m.row.values])
    same = (mine == ref).all(1)
    print(json.dumps(dict(rows=len(m), identical_windows=int(same.sum()), share=round(float(same.mean()), 5))))
    if same.mean() < 0.999:
        raise SystemExit("window extraction does not reproduce prep_h")


def published():
    """the two replicate tables, the both-replicate set, and a centre-base check on the UCSC genome"""
    t = {}
    for r, f in PUB.items():
        d = pd.read_csv(f, sep="\t")
        d["key"] = d.Chr + ":" + d.Sites.astype(str) + ":" + d.Strand
        t[r] = d
    both = t["rep1"].merge(t["rep2"][["key", "Ratio", "AGcov"]], on="key", suffixes=("", "_rep2"))
    fa = Fasta(REF / "hg38_ucsc.fa")
    base = np.array([fa.fetch(c, p - 1, p) for c, p in zip(both.Chr, both.Sites)])
    base = np.where(both.Strand.values == "-", np.char.translate(base.astype(str), str.maketrans("ACGT", "TGCA")), base)
    rep = dict(rep1=len(t["rep1"]), rep2=len(t["rep2"]), both=len(both), centre_A=round(float((base == "A").mean()), 5))
    print(json.dumps(rep))
    called = pd.concat([t["rep1"].key, t["rep2"].key]).drop_duplicates()
    W.mkdir(parents=True, exist_ok=True)
    both.to_parquet(W / "glori_both_reps.parquet", index=False)
    called.to_frame("key").to_parquet(W / "glori_called_any_rep.parquet", index=False)
    return rep


# `python -I` does not put the script's own directory on sys.path (-I implies -P), and stage_eval.sh runs
# this file with -I, so the sibling module is added explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from q14_genes import gene_of  # noqa: E402

ALLA_COLS = ["chr", "pos", "strand", "gene", "name", "trans", "isoform", "biotype", "nonCR", "counts", "total_cov",
             "AG", "A", "ratio", "P", "signal", "avgdepth", "tail"]


def read_alla(path):
    """GLORI-tools' unfiltered per-site table (m6A_caller output, A-cutoff 3), streamed; keeps A+G >= MIN_COV"""
    parts = []
    for ch in pd.read_csv(path, sep="\t", header=None, names=ALLA_COLS, usecols=range(17), chunksize=2_000_000,
                          dtype={"chr": str, "pos": np.int64, "strand": str, "gene": str, "AG": np.int32,
                                 "A": np.int32, "ratio": np.float32, "P": str}):
        ch = ch[ch.AG >= MIN_COV][["chr", "pos", "strand", "gene", "trans", "biotype", "AG", "A", "ratio", "P"]]
        parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    d["chr"] = d.chr.str.replace("_AG_converted", "", regex=False)
    d["key"] = d.chr + ":" + d.pos.astype(str) + ":" + d.strand
    return d


def build(alla_dir):
    alla_dir = Path(alla_dir)
    rep = {"min_cov": MIN_COV, "neg_max_rate": NEG_MAX_RATE}
    both = pd.read_parquet(W / "glori_both_reps.parquet")
    called = set(pd.read_parquet(W / "glori_called_any_rep.parquet").key)
    d = read_alla(alla_dir / "rep1.totalm6A.txt")
    rep["alla_rows_cov"] = len(d)
    # the re-run must reproduce the published rep1 calls where it covers them, or something in it is wrong
    pub1 = pd.read_csv(PUB["rep1"], sep="\t")
    pub1["key"] = pub1.Chr + ":" + pub1.Sites.astype(str) + ":" + pub1.Strand
    j = pub1.merge(d[["key", "ratio", "AG"]], on="key", suffixes=("_pub", ""))
    rep["pub_rep1_found_cov20"] = len(j)
    rep["pub_rep1_found_share_of_pub_cov20"] = round(len(j) / max(int((pub1.AGcov >= MIN_COV).sum()), 1), 4)
    rep["pub_rep1_ratio_spearman"] = round(float(j[["Ratio", "ratio"]].corr("spearman").iloc[0, 1]), 4)
    rep["pub_rep1_rerun_ratio_ge_0.1"] = round(float((j.ratio >= 0.1).mean()), 4)
    # GLORI-tools' call-every-A mode runs without base annotation, so its Gene column is "NA" on every row
    # (this emptied the frame and killed the build on 2026-11-26). Annotate from the same GRCh38.p13 / RefSeq 109
    # GTF the pipeline was given, which also supplies the gene ids the per-gene metric and bootstrap need.
    u2r = ucsc_to_refseq()
    d["Chrom"] = d.chr.map(u2r)
    rep["alla_rows_no_refseq_chrom"] = int(d.Chrom.isna().sum())
    d = d[d.Chrom.notna()].copy()
    rep["gene_column_from_glori_tools_nonnull"] = int(d.gene.notna().sum())   # expected 0; the bug this replaces
    d["gene"] = gene_of(d.Chrom.values, d.pos.values, d.strand.values).values
    rep["genic_rows"] = int(d.gene.notna().sum())
    rep["genes_annotated"] = int(pd.Series(d.gene).nunique())
    d = d[d.gene.notna()].copy()
    if not len(d):
        raise SystemExit("no site fell inside an annotated gene -- check the GTF and the chromosome mapping")
    pos = d[d.key.isin(set(both.key))].assign(label=1)
    neg = d[(d.ratio <= NEG_MAX_RATE) & ~d.key.isin(called)].assign(label=0)
    rep["positives"], rep["negatives"] = len(pos), len(neg)
    rep["both_rep_positives_not_covered"] = int(len(both) - len(pos))
    c = pd.concat([pos, neg], ignore_index=True)
    # (a) exact positions present in prep_h (any hg38 row). Chrom was mapped before the gene annotation above.
    rep["no_refseq_chrom"] = int(c.Chrom.isna().sum())   # always 0 now: see alla_rows_no_refseq_chrom, which
    #                                                       counts the drop where it actually happens, above
    meta = pd.read_parquet(P / "prep_h/meta.parquet", columns=["Assembly", "modType", "label", "part", "Chrom", "Pos",
                                                              "Strand"], filters=[("Assembly", "==", "hg38")])
    meta["key2"] = meta.Chrom.astype(str) + ":" + meta.Pos.astype(str) + ":" + meta.Strand.astype(str)
    c["key2"] = c.Chrom + ":" + c.pos.astype(str) + ":" + c.strand
    hit = meta[meta.key2.isin(set(c.key2))]
    cat = {}
    for k, g in hit.groupby("key2"):
        m6 = g.modType.astype(str) == "m6A"
        cat[k] = ("m6A_trainval" if (m6 & (g.part != -1)).any() else "m6A_test" if m6.any() else "other_mod")
    c["in_prep_h"] = c.key2.map(cat).fillna("no")
    rep["exact_overlap"] = {f"{lab}_{k}": int(v) for (lab, k), v in
                            c.groupby(["label", "in_prep_h"]).size().items()}
    # overlap of GLORI positives with HiRM's human m6A positives says whether the databases already hold GLORI
    hpos = set(meta[(meta.modType.astype(str) == "m6A") & (meta.label == 1)].key2)
    rep["positives_that_are_hirm_hg38_m6A_positives"] = int(c[(c.label == 1)].key2.isin(hpos).sum())
    c = c[c.in_prep_h == "no"].reset_index(drop=True)
    rep["after_exact_exclusion"] = {"positives": int(c.label.sum()), "negatives": int((c.label == 0).sum())}
    fa = Fasta(REF / "grch38_p14.fna")
    X = windows(fa, c.Chrom.values, c.pos.values, c.strand.values)
    centre_A = X[:, HALF] == 0
    rep["centre_not_A_dropped"] = int((~centre_A).sum())
    c, X = c[centre_A].reset_index(drop=True), X[centre_A]
    k = X[:, HALF - 2:HALF + 3]
    c["kmer5"] = ["".join("ACGTN"[i] for i in r) for r in k]
    c["drach"] = c.kmer5.str.fullmatch("[AGT][AG]AC[ACT]")
    c["id"] = np.arange(len(c))
    c.drop(columns=["key2"]).to_parquet(W / "candidates.parquet", index=False)
    np.save(W / "windows.npy", X)
    rep["final"] = {"positives": int(c.label.sum()), "negatives": int((c.label == 0).sum()),
                    "genes": int(c.gene.nunique()), "genes_with_positive": int(c[c.label == 1].gene.nunique()),
                    "drach_positives": int(c[c.label == 1].drach.sum()), "drach_negatives": int(c[c.label == 0].drach.sum())}
    json.dump(rep, open(W / "build_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check_windows":
        check_windows()
    elif cmd == "published":
        published()
    elif cmd == "build":
        build(sys.argv[2])
