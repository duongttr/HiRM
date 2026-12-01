"""One assembly's GFF3 -> the interval arrays the feature builder needs, cached as a single .npz.

Why parse the GFF again instead of reading the metadata the databases already carry: RMBase and the five atlases
record `Region`, `geneID`, `geneType` for their POSITIVE sites only. A negative has none of that, so any feature
taken from those fields would be present for one class and missing for the other -- a label in disguise. Every
feature in this folder is computed the same way for both classes from (Assembly, Chrom, Pos, Strand) + the GFF
the negative sampler itself used (`logs_negatives_*/annotation.tsv` pins the SHA-256 of each file).

What a transcript is here, across three dialects of GFF3:
  * NCBI eukaryote   gene -> mRNA/lnc_RNA/tRNA/... -> exon, CDS      (Parent=rna-XXX)
  * Ensembl          gene -> mRNA -> exon, CDS, five_prime_UTR, ...  (Parent=transcript:XXX)
  * NCBI prokaryote  gene -> CDS directly, no mRNA and no exon       (Parent=gene-XXX)
so a transcript is any feature that owns exon or CDS children, plus any RNA-typed feature; a transcript with no
exon children falls back to its CDS pieces, and failing that to its own span as a single exon. Without that
fallback every bacterial genome in this dataset would come out as pure intergenic.

Written arrays (all 1-based inclusive genomic coordinates, as in the GFF):
  tx_*        one row per transcript: chrom id, strand, start, end, cds_start/cds_end (0 = non-coding),
              biotype code, priority (MANE Select > canonical > coding > other), gene id, exon offsets
  ex_start/ex_end         exons of every transcript, concatenated, transcript by transcript (CSR via tx_exon_off)
  cls_*                   per (chrom, strand, class) sorted interval starts/ends for the five region classes
                          CDS / 5UTR / 3UTR / ncRNA_exon / intron, and the transcript spans (for antisense)
  jx_*                    every exon boundary per (chrom, strand), sorted (junction distances)
  seg_*                   the representative-transcript segmentation: non-overlapping segments per (chrom,
                          strand) carrying the transcript a site in them is described by

usage: python gffcache.py <assembly> [--out DIR]
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

ASSEMBLIES = Path("/CBBL/home/duongtt/Projects/OmniRM/rnadata/assemblies")

TX_TYPES = {"mRNA", "transcript", "primary_transcript", "pseudogenic_transcript", "unconfirmed_transcript",
            "lnc_RNA", "ncRNA", "tRNA", "rRNA", "snoRNA", "snRNA", "miRNA", "misc_RNA", "antisense_RNA",
            "telomerase_RNA", "RNase_P_RNA", "RNase_MRP_RNA", "SRP_RNA", "Y_RNA", "vault_RNA", "scRNA",
            "guide_RNA", "piRNA", "rasiRNA", "siRNA", "tmRNA", "C_gene_segment", "V_gene_segment",
            "D_gene_segment", "J_gene_segment"}
CHILD_TYPES = {"exon", "CDS", "five_prime_UTR", "three_prime_UTR"}

# biotype -> code; index 0 is "no transcript"
BIOTYPES = ["none", "protein_coding", "lncRNA", "tRNA", "rRNA", "sno_sn_RNA", "pseudogene", "other_ncRNA"]
BIO = {b: i for i, b in enumerate(BIOTYPES)}
# the seven classes of the negative sampler, in its own precedence order (see NGUYEN_TAC_TAO_NEGATIVE.md)
CLASSES = ["CDS", "5UTR", "3UTR", "ncRNA_exon", "intron", "antisense", "intergenic"]


def biotype_code(raw):
    s = (raw or "").lower()
    if not s:
        return BIO["other_ncRNA"]
    if "protein_coding" in s or s in ("mrna", "cds"):
        return BIO["protein_coding"]
    if "pseudogen" in s:
        return BIO["pseudogene"]
    if "lnc" in s or "lincrna" in s:
        return BIO["lncRNA"]
    if s.startswith("trna") or "trna" in s:
        return BIO["tRNA"]
    if s.startswith("rrna") or "rrna" in s:
        return BIO["rRNA"]
    if "snorna" in s or "snrna" in s or "scarna" in s:
        return BIO["sno_sn_RNA"]
    return BIO["other_ncRNA"]


def attrs(field):
    out = {}
    for part in field.rstrip(";").split(";"):
        if "=" in part:
            k, _, v = part.partition("=")
            out[k.strip()] = v
    return out


def parse(path):
    """GFF3 -> (transcripts dict, exon lists, cds lists), one pass, nothing but the columns we use."""
    tx = {}                                   # id -> dict
    kids = {}                                 # parent id -> {"exon": [...], "CDS": [...], "5UTR": [...], "3UTR": [...]}
    gene_biotype = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            kind = f[2]
            if kind in ("region", "chromosome", "biological_region", "match", "cDNA_match", "enhancer",
                        "silencer", "sequence_feature", "D_loop", "centromere"):
                continue
            a = attrs(f[8])
            if kind in CHILD_TYPES:
                for parent in a.get("Parent", "").split(","):
                    if not parent:
                        continue
                    key = {"five_prime_UTR": "5UTR", "three_prime_UTR": "3UTR"}.get(kind, kind)
                    kids.setdefault(parent, {}).setdefault(key, []).append((int(f[3]), int(f[4])))
                continue
            ident = a.get("ID")
            if kind in ("gene", "ncRNA_gene", "pseudogene"):
                if ident:
                    gene_biotype[ident] = a.get("gene_biotype") or a.get("biotype") or ""
                    tx[ident] = dict(chrom=f[0], strand=f[6], start=int(f[3]), end=int(f[4]), gene=ident,
                                     biotype=a.get("gene_biotype") or a.get("biotype") or "", tag=a.get("tag", ""),
                                     is_gene=True)
                continue
            if ident and (kind in TX_TYPES or kind.endswith("RNA")):
                tx[ident] = dict(chrom=f[0], strand=f[6], start=int(f[3]), end=int(f[4]),
                                 gene=a.get("Parent", ident).split(",")[0],
                                 biotype=a.get("biotype") or a.get("transcript_biotype") or a.get("gbkey") or "",
                                 tag=a.get("tag", ""), is_gene=False)
    return tx, kids, gene_biotype


def build(assembly, out_dir):
    t0 = time.time()
    adir = ASSEMBLIES / assembly / "annotation"
    files = sorted(p for p in adir.iterdir() if p.name.endswith((".gff.gz", ".gff3.gz", ".gff", ".gff3")))
    if not files:
        raise SystemExit(f"{assembly}: no annotation file in {adir}")
    path = files[0]
    tx, kids, gene_biotype = parse(path)

    # a transcript is anything with exon/CDS children, plus the RNA-typed features; a gene is kept only when it
    # owns children itself and no transcript stands between (the prokaryote case)
    rows = []
    for ident, t in tx.items():
        ch = kids.get(ident, {})
        exons = ch.get("exon") or ch.get("CDS") or ([] if t["is_gene"] else [(t["start"], t["end"])])
        if t["is_gene"] and not ch:
            continue                                      # a gene whose transcripts carry the children
        if not exons:
            exons = [(t["start"], t["end"])]
        cds = ch.get("CDS", [])
        bt = t["biotype"] or gene_biotype.get(t["gene"], "")
        tag = t["tag"]
        prio = 4 if "MANE Select" in tag else 3 if ("canonical" in tag or "RefSeq Select" in tag) else \
            2 if "protein_coding" in (bt or "").lower() or cds else 1
        rows.append(dict(ident=ident, chrom=t["chrom"], strand=t["strand"], start=t["start"], end=t["end"],
                         exons=sorted(exons), cds=sorted(cds), bio=biotype_code(bt), prio=prio, gene=t["gene"]))
    if not rows:
        raise SystemExit(f"{assembly}: no transcript found in {path.name}")

    chroms = sorted({r["chrom"] for r in rows})
    cid = {c: i for i, c in enumerate(chroms)}
    rows.sort(key=lambda r: (cid[r["chrom"]], r["strand"] != "+", r["start"], r["end"]))

    n = len(rows)
    tx_chrom = np.array([cid[r["chrom"]] for r in rows], np.int32)
    tx_strand = np.array([1 if r["strand"] == "+" else 0 for r in rows], np.int8)
    tx_start = np.array([r["start"] for r in rows], np.int64)
    tx_end = np.array([r["end"] for r in rows], np.int64)
    tx_bio = np.array([r["bio"] for r in rows], np.int8)
    tx_prio = np.array([r["prio"] for r in rows], np.int8)
    tx_cds_s = np.array([min(c[0] for c in r["cds"]) if r["cds"] else 0 for r in rows], np.int64)
    tx_cds_e = np.array([max(c[1] for c in r["cds"]) if r["cds"] else 0 for r in rows], np.int64)
    off = np.zeros(n + 1, np.int64)
    for i, r in enumerate(rows):
        off[i + 1] = off[i] + len(r["exons"])
    ex_s = np.fromiter((e[0] for r in rows for e in r["exons"]), np.int64, int(off[-1]))
    ex_e = np.fromiter((e[1] for r in rows for e in r["exons"]), np.int64, int(off[-1]))

    # ---- per (chrom, strand) class intervals -------------------------------------------------------------------
    cls_idx = {c: i for i, c in enumerate(["CDS", "5UTR", "3UTR", "ncRNA_exon", "intron", "span"])}
    buckets = {}                                          # (chrom, strand, class) -> [starts], [ends]

    def add(c, st, cl, s, e):
        if e < s:
            return
        b = buckets.setdefault((c, st, cl), ([], []))
        b[0].append(s)
        b[1].append(e)

    for i, r in enumerate(rows):
        c, st = cid[r["chrom"]], (1 if r["strand"] == "+" else 0)
        add(c, st, cls_idx["span"], r["start"], r["end"])
        coding = bool(r["cds"])
        cs, ce = (tx_cds_s[i], tx_cds_e[i]) if coding else (0, 0)
        exons = r["exons"]
        for j, (s, e) in enumerate(exons):
            if j:
                add(c, st, cls_idx["intron"], exons[j - 1][1] + 1, s - 1)
            if not coding:
                add(c, st, cls_idx["ncRNA_exon"], s, e)
                continue
            add(c, st, cls_idx["CDS"], max(s, cs), min(e, ce))
            left, right = (s, min(e, cs - 1)), (max(s, ce + 1), e)      # genomic sides of the CDS
            five, three = (left, right) if st == 1 else (right, left)
            add(c, st, cls_idx["5UTR"], *five)
            add(c, st, cls_idx["3UTR"], *three)

    keys = sorted(buckets)
    cls_key = np.array([[k[0], k[1], k[2]] for k in keys], np.int32) if keys else np.zeros((0, 3), np.int32)
    cls_off = np.zeros(len(keys) + 1, np.int64)
    starts, ends = [], []
    for i, k in enumerate(keys):
        s = np.sort(np.array(buckets[k][0], np.int64))
        e = np.sort(np.array(buckets[k][1], np.int64))
        starts.append(s)
        ends.append(e)
        cls_off[i + 1] = cls_off[i] + len(s)
    cls_s = np.concatenate(starts) if starts else np.zeros(0, np.int64)
    cls_e = np.concatenate(ends) if ends else np.zeros(0, np.int64)

    # ---- junctions: every exon boundary, per (chrom, strand) ---------------------------------------------------
    jx = {}
    for i, r in enumerate(rows):
        c, st = cid[r["chrom"]], (1 if r["strand"] == "+" else 0)
        if len(r["exons"]) < 2:
            continue
        lst = jx.setdefault((c, st), [])
        for j, (s, e) in enumerate(r["exons"]):
            if j:
                lst.append(s)
            if j < len(r["exons"]) - 1:
                lst.append(e)
    jk = sorted(jx)
    jx_key = np.array(jk, np.int32).reshape(-1, 2) if jk else np.zeros((0, 2), np.int32)
    jx_off = np.zeros(len(jk) + 1, np.int64)
    parts = []
    for i, k in enumerate(jk):
        v = np.unique(np.array(jx[k], np.int64))
        parts.append(v)
        jx_off[i + 1] = jx_off[i] + len(v)
    jx_pos = np.concatenate(parts) if parts else np.zeros(0, np.int64)

    # ---- representative transcript: one per gene, then a non-overlapping segmentation ---------------------------
    best = {}
    for i, r in enumerate(rows):
        key = (r["gene"], r["chrom"], r["strand"])
        score = (tx_prio[i], int(tx_cds_e[i] - tx_cds_s[i]), int(tx_end[i] - tx_start[i]))
        if key not in best or score > best[key][0]:
            best[key] = (score, i)
    reps = sorted(v[1] for v in best.values())
    seg_key, seg_start, seg_tx = [], [], []
    rep_by_cs = {}
    for i in reps:
        rep_by_cs.setdefault((int(tx_chrom[i]), int(tx_strand[i])), []).append(i)
    for key, idxs in sorted(rep_by_cs.items()):
        bounds = np.unique(np.concatenate([tx_start[idxs], tx_end[idxs] + 1]))
        order = sorted(idxs, key=lambda i: (tx_prio[i], tx_end[i] - tx_start[i]))   # worst first, best paints over
        cover = np.full(len(bounds) - 1, -1, np.int64)
        for i in order:
            lo = int(np.searchsorted(bounds, tx_start[i]))
            hi = int(np.searchsorted(bounds, tx_end[i] + 1))
            cover[lo:hi] = i
        for b, t in zip(bounds[:-1], cover):
            seg_key.append(key)
            seg_start.append(b)
            seg_tx.append(t)
        seg_key.append(key)                                       # a closing sentinel: nothing past the last end
        seg_start.append(bounds[-1])
        seg_tx.append(-1)

    out = dict(
        assembly=np.array([assembly]), gff=np.array([path.name]),
        chroms=np.array(chroms), biotypes=np.array(BIOTYPES), classes=np.array(CLASSES),
        tx_chrom=tx_chrom, tx_strand=tx_strand, tx_start=tx_start, tx_end=tx_end, tx_cds_s=tx_cds_s,
        tx_cds_e=tx_cds_e, tx_bio=tx_bio, tx_prio=tx_prio, tx_exon_off=off, ex_start=ex_s, ex_end=ex_e,
        cls_key=cls_key, cls_off=cls_off, cls_s=cls_s, cls_e=cls_e,
        jx_key=jx_key, jx_off=jx_off, jx_pos=jx_pos,
        seg_key=np.array(seg_key, np.int32).reshape(-1, 2) if seg_key else np.zeros((0, 2), np.int32),
        seg_start=np.array(seg_start, np.int64), seg_tx=np.array(seg_tx, np.int64))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{assembly}.npz", **out)
    report = dict(assembly=assembly, gff=path.name, transcripts=n, exons=int(off[-1]), genes=len(best),
                  chroms=len(chroms), coding=int((tx_cds_e > 0).sum()), mane=int((tx_prio == 4).sum()),
                  canonical=int((tx_prio == 3).sum()), segments=len(seg_tx), seconds=round(time.time() - t0, 1))
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("assembly")
    ap.add_argument("--out", default="/CBBL/home/duongtt/rm_project/panrm/prep_h/annot/cache")
    a = ap.parse_args()
    build(a.assembly, Path(a.out))
