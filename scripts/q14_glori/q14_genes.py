"""Gene annotation for the GLORI all-A sites, from the RefSeq GTF, because GLORI-tools does not supply one.

Why this exists
---------------
`scripts/q14_glori/q14_sites.py` kept only sites inside an annotated gene and read that from the `Gene` column of
GLORI-tools' per-site table. In the "call every A" mode the pipeline is run in (`-c 1 -C 0 -r 0 -p 1.1 -adp 1.1
-s 0`), GLORI-tools runs *without base annotation*, so that column is "NA" on every one of the 19.7 M rows even
though `-a gtf.ens.tbl2` is passed. The filter therefore emptied the frame and the build died downstream with
"Can only use .str accessor with string values, not floating" (job 14312, 2026-11-25).

Annotating here from the same GRCh38.p13 / RefSeq 109 GTF that GLORI-tools was given costs a few minutes and
avoids repeating the day-long alignment. It also yields the gene identifiers the per-gene ranking metric and the
gene-level bootstrap need.

A position is assigned the gene whose interval contains it ON THE SAME STRAND; where several genes overlap, the
shortest is taken, so a site inside a small gene nested in a long one is credited to the small one. Positions in
no annotated gene get NaN and are dropped by the caller, as before.

usage:
    from q14_genes import gene_of
    d["gene"] = gene_of(d.Chrom.values, d.pos.values, d.strand.values)   # Chrom = RefSeq accession, pos 1-based
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

GTF = Path("/CBBL/home/duongtt/rm_project/nanoporeRM/data/glori_ref/gtf")
_CACHE = Path("/CBBL/home/duongtt/rm_project/panrm/runs_h/q14_glori/ref/refseq109_genes.parquet")
_ID = re.compile(r'gene_id "([^"]+)"')


def gene_table():
    """one row per gene feature of the GTF: chrom (RefSeq accession), 1-based start/end, strand, gene_id"""
    sig = f"{GTF.stat().st_size}:{GTF.stat().st_mtime_ns}"
    if _CACHE.exists():
        t = pd.read_parquet(_CACHE)
        if t.attrs.get("gtf_sig") == sig or (_CACHE.with_suffix(".sig").exists()
                                             and _CACHE.with_suffix(".sig").read_text().strip() == sig):
            return t
        print(f"{_CACHE.name}: GTF changed, rebuilding", flush=True)
    rows = []
    with open(GTF) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            c = line.split("\t", 9)
            if len(c) < 9 or c[2] != "gene":
                continue
            m = _ID.search(c[8])
            if m:
                rows.append((c[0], int(c[3]), int(c[4]), c[6], m.group(1)))
    t = pd.DataFrame(rows, columns=["chrom", "start", "end", "strand", "gene"])
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(_CACHE, index=False)
    _CACHE.with_suffix(".sig").write_text(sig)
    return t


def gene_of(chrom, pos, strand, table=None):
    """gene of each (chrom, 1-based pos, strand), or NaN. Vectorised per (chrom, strand) group."""
    t = gene_table() if table is None else table
    q = pd.DataFrame(dict(chrom=np.asarray(chrom, dtype=object), pos=np.asarray(pos, dtype=np.int64),
                          strand=np.asarray(strand, dtype=object)))
    out = np.full(len(q), None, dtype=object)
    t = t.sort_values(["chrom", "strand", "start"], kind="stable")
    for (ch, st), g in t.groupby(["chrom", "strand"], sort=False):
        sel = np.flatnonzero((q.chrom.values == ch) & (q.strand.values == st))
        if not len(sel):
            continue
        starts = g.start.to_numpy(); ends = g.end.to_numpy()
        names = g.gene.to_numpy(object); span = ends - starts
        longest = int(span.max())
        p = q.pos.values[sel]
        # every gene that can contain p has start in [p - longest, p]
        hi = np.searchsorted(starts, p, side="right")
        lo = np.searchsorted(starts, p - longest, side="left")
        for k in range(len(sel)):
            a, b = lo[k], hi[k]
            if a >= b:
                continue
            cand = np.flatnonzero(ends[a:b] >= p[k])
            if len(cand):
                j = a + cand[np.argmin(span[a:b][cand])]      # the shortest containing gene
                out[sel[k]] = names[j]
    return pd.Series(out, dtype=object)


if __name__ == "__main__":
    t = gene_table()
    print(f"{len(t):,} gene features, {t.chrom.nunique()} sequences, {t.gene.nunique():,} distinct gene ids")
    chrom = ["NC_000001.11"] * 4
    pos = [11900, 14500, 1, 1014332]
    strand = ["+", "-", "+", "+"]
    print(pd.DataFrame(dict(chrom=chrom, pos=pos, strand=strand, gene=gene_of(chrom, pos, strand).values)))
