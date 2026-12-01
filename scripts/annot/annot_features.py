"""The annotation feature block of RNA_MOD_MODEL_DESIGN_SPEC.md §B.3, for one assembly's rows of prep_h.

One rule decides what is in here and what is not: a feature must be computable from (Assembly, Chrom, Pos,
Strand) plus the GFF, identically for a positive and for a negative. Everything the databases know only about
their positives -- assay, cell line, GEO sample, RMBase's own `Region`/`geneType`, its score -- is left out of
the model on purpose: a negative has no such record, so the feature would separate the classes by being present.
Those fields are read in audit.py instead, where they belong: as strata to report over and as held-out
technologies, never as inputs.

Two features the spec asks for are deliberately absent:
  * `unpaired_prob` / secondary structure. It is already measured in this project (scripts/structure_probe.py,
    figure 7): unpaired probability used as a score has median AUROC 0.552 over 24 pairs and the trained model's
    own ISM shows it does not use pairing (paired - unpaired +0.042, Wilcoxon P = 0.76). Folding 18.8 M windows
    to add a feature that was measured not to carry the signal is not worth a day of CPU.
  * `dist_junction_max` / `_mean` over all covering transcripts. The min is here (`dist_jx_any`); the max and
    mean need the per-transcript set at each site, which is the one quantity that cannot be had from a
    searchsorted count. `n_tx_covering` and `region_entropy` already carry how ambiguous the site is.

Coordinates: `Pos` is already in the GFF's own 1-based space, not the BED convention of the source database.
That is measured, not assumed: `audit.py validate` recomputes the region class of 574,403 negatives at Pos+0 and
at Pos+1 and compares both against the class the negative sampler itself recorded. Pos+0 agrees on 99.85 % of
them and Pos+1 on 99.50 %, and Pos+0 is the better of the two in all 27 assemblies. The same check validates
this file's GFF parsing and class precedence against an independent implementation -- the sampler's own.

usage: python annot_features.py <assembly> [--prep prep_h] [--out prep_h/annot]
       writes <out>/rows/<assembly>.npz: row (int64, index into meta.parquet) and feat (float32 [n, F])
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# ---- the feature table: (name, group). "qual" and "seq" are never dropped; the rest are the annotation block ----
COLS = ([(f"region_{c}", "region") for c in ["CDS", "5UTR", "3UTR", "ncRNA_exon", "intron", "antisense",
                                             "intergenic"]]
        + [("log_n_tx_covering", "ambig"), ("region_entropy", "ambig"), ("is_constitutive_exon", "ambig"),
           ("log_dist_jx_any", "ambig")]
        + [("log_tx_length", "tx"), ("log_n_exons", "tx")]
        + [(f"biotype_{b}", "tx") for b in ["none", "protein_coding", "lncRNA", "tRNA", "rRNA", "sno_sn_RNA",
                                            "pseudogene", "other_ncRNA"]]
        + [("rel_pos_tx", "pos"), ("signed_log_dist_start", "pos"), ("signed_log_dist_stop", "pos"),
           ("log_dist_TSS", "pos"), ("log_dist_polyA", "pos")]
        + [("signed_log_dist_up_jx", "exon"), ("signed_log_dist_down_jx", "exon"), ("log_exon_length", "exon"),
           ("rel_pos_in_exon", "exon"), ("is_first_exon", "exon"), ("is_last_exon", "exon"),
           ("is_single_exon", "exon"), ("exon_rank_norm", "exon")]
        + [("gc_41", "seq"), ("gc_201", "seq"), ("gc_1001", "seq")]
        + [("annot_full", "qual"), ("annot_gene_only", "qual"), ("annot_none", "qual"), ("has_rep_tx", "qual")])
NAMES = [c[0] for c in COLS]
IDX = {n: i for i, n in enumerate(NAMES)}
F = len(COLS)
SENSE_CLASSES = ["CDS", "5UTR", "3UTR", "ncRNA_exon", "intron"]
CLS_ORDER = {"CDS": 0, "5UTR": 1, "3UTR": 2, "ncRNA_exon": 3, "intron": 4, "span": 5}


def slog(x):
    """signed log1p: keeps the sign of a distance and compresses its size (spec §B.3)"""
    return np.sign(x) * np.log1p(np.abs(x))


def covering_counts(key_rows, cls_key, cls_off, cls_s, cls_e, pos, chrom, strand):
    """how many intervals of each class cover each site -> int32 [n, 6], one searchsorted pair per bucket"""
    out = np.zeros((len(pos), 6), np.int32)
    lut = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(cls_key)}
    for (c, st), rows in key_rows.items():
        p = pos[rows]
        for cl in range(6):
            i = lut.get((c, st, cl))
            if i is None:
                continue
            a, b = int(cls_off[i]), int(cls_off[i + 1])
            out[rows, cl] = (np.searchsorted(cls_s[a:b], p, "right")
                             - np.searchsorted(cls_e[a:b], p, "left"))
    return out


def build(assembly, prep, out_dir, offset=0):
    t0 = time.time()
    cache = np.load(Path(out_dir) / "cache" / f"{assembly}.npz", allow_pickle=False)
    meta = pq.read_table(Path(prep) / "meta.parquet",
                         columns=["row", "Assembly", "Chrom", "Pos", "Strand"]).to_pandas()
    meta = meta[meta.Assembly.astype(str) == assembly]
    n = len(meta)
    if not n:
        raise SystemExit(f"{assembly}: no rows in {prep}/meta.parquet")
    rows = meta.row.values.astype(np.int64)
    pos = meta.Pos.values.astype(np.int64) + offset
    strand = (meta.Strand.astype(str).values == "+").astype(np.int8)
    chrom_lut = {c: i for i, c in enumerate(cache["chroms"].tolist())}
    chrom = np.array([chrom_lut.get(c, -1) for c in meta.Chrom.astype(str).values], np.int32)
    feat = np.zeros((n, F), np.float32)

    known = chrom >= 0
    # annotation quality of the whole assembly: can a UTR be told from a CDS here at all?
    coding = cache["tx_cds_e"] > 0
    off_, ex_s, ex_e = cache["tx_exon_off"], cache["ex_start"], cache["ex_end"]
    span_len = (cache["tx_end"] - cache["tx_start"] + 1)
    cds_len = np.where(coding, cache["tx_cds_e"] - cache["tx_cds_s"] + 1, 0)
    with_utr = coding & (cds_len < span_len - 2)
    quality = "full" if coding.sum() and with_utr.sum() / max(coding.sum(), 1) >= 0.5 else "gene_only"
    feat[known, IDX[f"annot_{quality}"]] = 1.0
    feat[~known, IDX["annot_none"]] = 1.0

    # rows grouped by (chrom, strand), without a Python loop over 8 M rows
    kk = np.where(known, chrom.astype(np.int64) * 2 + strand, -1)
    o = np.argsort(kk, kind="stable")
    o = o[kk[o] >= 0]
    key_rows = {}
    if len(o):
        cuts = np.flatnonzero(np.diff(kk[o])) + 1
        for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(o)]])):
            v = int(kk[o[a]])
            key_rows[(v // 2, v % 2)] = o[a:b]
    other_rows = {(c, 1 - st): v for (c, st), v in key_rows.items()}      # for antisense: the opposite strand

    cnt = covering_counts(key_rows, cache["cls_key"], cache["cls_off"], cache["cls_s"], cache["cls_e"],
                          pos, chrom, strand)
    anti = covering_counts(other_rows, cache["cls_key"], cache["cls_off"], cache["cls_s"], cache["cls_e"],
                           pos, chrom, strand)[:, CLS_ORDER["span"]]

    # region class, in the precedence order the negative sampler used
    sense = cnt[:, :5]
    assigned = np.zeros(n, bool)
    for ci, name in enumerate(SENSE_CLASSES):
        hit = known & ~assigned & (sense[:, ci] > 0)
        feat[hit, IDX[f"region_{name}"]] = 1.0
        assigned |= hit
    hit = known & ~assigned & (anti > 0)
    feat[hit, IDX["region_antisense"]] = 1.0
    assigned |= hit
    feat[known & ~assigned, IDX["region_intergenic"]] = 1.0

    # how ambiguous the annotation is at this site (spec §B.5)
    ntx = cnt[:, CLS_ORDER["span"]].astype(np.float64)
    feat[:, IDX["log_n_tx_covering"]] = np.log1p(ntx)
    p = sense.astype(np.float64)
    tot = p.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(tot > 0, p / np.maximum(tot, 1e-9), 0.0)
        ent = -(np.where(q > 0, q * np.log(q), 0.0)).sum(1) / np.log(len(SENSE_CLASSES))
    feat[:, IDX["region_entropy"]] = ent
    exonic_any = sense[:, [0, 1, 2, 3]].sum(1) > 0
    feat[:, IDX["is_constitutive_exon"]] = (exonic_any & (sense[:, 4] == 0)).astype(np.float32)

    # nearest exon boundary of any transcript on this strand
    jx_key, jx_off, jx_pos = cache["jx_key"], cache["jx_off"], cache["jx_pos"]
    jlut = {(int(a), int(b)): i for i, (a, b) in enumerate(jx_key)}
    dist_jx = np.full(n, np.nan)
    for (c, st), r in key_rows.items():
        i = jlut.get((c, st))
        if i is None:
            continue
        a, b = int(jx_off[i]), int(jx_off[i + 1])
        v = jx_pos[a:b]
        k = np.clip(np.searchsorted(v, pos[r]), 0, len(v) - 1)
        d = np.abs(v[k] - pos[r])
        k2 = np.clip(k - 1, 0, len(v) - 1)
        dist_jx[r] = np.minimum(d, np.abs(v[k2] - pos[r]))
    feat[:, IDX["log_dist_jx_any"]] = np.where(np.isnan(dist_jx), 0.0, np.log1p(np.nan_to_num(dist_jx)))

    # ---- representative transcript ------------------------------------------------------------------------------
    seg_key, seg_start, seg_tx = cache["seg_key"], cache["seg_start"], cache["seg_tx"]
    slut = {}
    if len(seg_key):
        order = np.lexsort((seg_start, seg_key[:, 1], seg_key[:, 0]))
        seg_key, seg_start, seg_tx = seg_key[order], seg_start[order], seg_tx[order]
        bounds = np.flatnonzero(np.diff(seg_key[:, 0] * 2 + seg_key[:, 1], prepend=-1))
        for bi, b in enumerate(bounds):
            e = bounds[bi + 1] if bi + 1 < len(bounds) else len(seg_key)
            slut[(int(seg_key[b, 0]), int(seg_key[b, 1]))] = (b, e)
    rep = np.full(n, -1, np.int64)
    for (c, st), r in key_rows.items():
        se = slut.get((c, st))
        if se is None:
            continue
        a, b = se
        k = np.searchsorted(seg_start[a:b], pos[r], "right") - 1
        ok = k >= 0
        rep[r[ok]] = seg_tx[a:b][k[ok]]
    feat[:, IDX["has_rep_tx"]] = (rep >= 0).astype(np.float32)

    tx_start, tx_end = cache["tx_start"], cache["tx_end"]
    tx_cds_s, tx_cds_e, tx_bio = cache["tx_cds_s"], cache["tx_cds_e"], cache["tx_bio"]
    have = np.flatnonzero(rep >= 0)
    if len(have):
        feat[have, IDX["log_tx_length"]] = np.log1p(tx_end[rep[have]] - tx_start[rep[have]] + 1)
        nex = (off_[rep[have] + 1] - off_[rep[have]])
        feat[have, IDX["log_n_exons"]] = np.log1p(nex)
        feat[have, IDX["is_single_exon"]] = (nex == 1).astype(np.float32)
        bio = tx_bio[rep[have]]
        bionames = cache["biotypes"].tolist()
        for code in np.unique(bio):
            m = have[bio == code]
            feat[m, IDX[f"biotype_{bionames[int(code)]}"]] = 1.0

        # per representative transcript: everything that needs its exon list
        order = np.argsort(rep[have], kind="stable")
        hv = have[order]
        t = rep[hv]
        cuts = np.flatnonzero(np.diff(t)) + 1
        for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(hv)]])):
            ti = int(t[a])
            r = hv[a:b]
            p_ = pos[r]
            es, ee = ex_s[off_[ti]:off_[ti + 1]], ex_e[off_[ti]:off_[ti + 1]]
            ne = len(es)
            plus = bool(cache["tx_strand"][ti])
            lens = ee - es + 1
            cum = np.concatenate([[0], np.cumsum(lens)])                 # exonic length before each exon, 5'->3'
            total = int(cum[-1])
            k = np.clip(np.searchsorted(es, p_, "right") - 1, 0, ne - 1)
            inside = (p_ >= es[k]) & (p_ <= ee[k])
            # spliced coordinate (mature RNA), 0-based from the transcript's 5' end
            if plus:
                spl = cum[k] + (p_ - es[k])
            else:
                spl = (total - (cum[k] + (p_ - es[k]))) - 1
            # outside any exon (an intronic site) the spliced coordinate does not exist: fall back to the
            # genomic distance to the transcript's two ends, and keep rel_pos at the midpoint
            spl = np.clip(spl, 0, max(total - 1, 0))
            feat[r, IDX["rel_pos_tx"]] = np.where(inside, spl / max(total - 1, 1), 0.5)
            d5 = np.where(inside, spl, np.abs(p_ - (tx_start[ti] if plus else tx_end[ti])))
            d3 = np.where(inside, total - 1 - spl, np.abs(p_ - (tx_end[ti] if plus else tx_start[ti])))
            feat[r, IDX["log_dist_TSS"]] = np.log1p(np.maximum(d5, 0))
            feat[r, IDX["log_dist_polyA"]] = np.log1p(np.maximum(d3, 0))
            # CDS start / stop, as spliced distances when both the site and the codon are exonic
            if tx_cds_e[ti] > 0:
                for tag, cpos in (("start", tx_cds_s[ti] if plus else tx_cds_e[ti]),
                                  ("stop", tx_cds_e[ti] if plus else tx_cds_s[ti])):
                    kc = int(np.clip(np.searchsorted(es, cpos, "right") - 1, 0, ne - 1))
                    c_in = es[kc] <= cpos <= ee[kc]
                    cspl = (cum[kc] + (cpos - es[kc])) if plus else (total - (cum[kc] + (cpos - es[kc])) - 1)
                    d = np.where(inside & c_in, spl - cspl, (p_ - cpos) * (1 if plus else -1))
                    feat[r, IDX[f"signed_log_dist_{tag}"]] = slog(np.nan_to_num(d))
            # exon geometry and the two junction distances, oriented 5' -> 3'
            rank = k if plus else (ne - 1 - k)
            feat[r, IDX["exon_rank_norm"]] = np.where(inside, rank / max(ne - 1, 1), 0.0)
            feat[r, IDX["is_first_exon"]] = (inside & (rank == 0)).astype(np.float32)
            feat[r, IDX["is_last_exon"]] = (inside & (rank == ne - 1)).astype(np.float32)
            feat[r, IDX["log_exon_length"]] = np.log1p(np.where(inside, lens[k], 0))
            off5 = np.maximum(np.where(plus, p_ - es[k], ee[k] - p_), 0)   # to this exon's 5' edge
            off3 = np.maximum(np.where(plus, ee[k] - p_, p_ - es[k]), 0)
            has5 = rank > 0
            has3 = rank < ne - 1
            feat[r, IDX["rel_pos_in_exon"]] = np.where(inside, off5 / np.maximum(lens[k] - 1, 1), 0.0)
            feat[r, IDX["signed_log_dist_up_jx"]] = np.where(inside & has5, -np.log1p(off5), 0.0)
            feat[r, IDX["signed_log_dist_down_jx"]] = np.where(inside & has3, np.log1p(off3), 0.0)

    # ---- GC content, straight from the encoded windows ----------------------------------------------------------
    X = np.load(Path(prep) / "seq_1001.npy", mmap_mode="r")
    mid = (X.shape[1] - 1) // 2
    o = np.argsort(rows, kind="stable")                   # read the memmap in ascending row order, once
    for i in range(0, n, 1 << 16):
        sl = o[i:i + (1 << 16)]
        w = np.asarray(X[rows[sl]])
        isgc = (w == 1) | (w == 2)
        for name, half in (("gc_41", 20), ("gc_201", 100), ("gc_1001", 500)):
            feat[sl, IDX[name]] = (isgc[:, mid - half:mid + half + 1].sum(1) / (2 * half + 1)).astype(np.float32)

    out = Path(out_dir) / "rows"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{assembly}.npz", row=rows, feat=feat)
    cls = {c: float(feat[:, IDX[f"region_{c}"]].mean()) for c in
           ["CDS", "5UTR", "3UTR", "ncRNA_exon", "intron", "antisense", "intergenic"]}
    report = dict(assembly=assembly, rows=int(n), quality=quality, chrom_unknown=int((~known).sum()),
                  with_rep_tx=round(float((rep >= 0).mean()), 4), region=({k: round(v, 4) for k, v in cls.items()}),
                  seconds=round(time.time() - t0, 1))
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("assembly")
    ap.add_argument("--prep", default="/CBBL/home/duongtt/rm_project/panrm/prep_h")
    ap.add_argument("--out", default="/CBBL/home/duongtt/rm_project/panrm/prep_h/annot")
    ap.add_argument("--offset", type=int, default=0, help="Pos -> GFF coordinate; 0 = Pos is already 1-based (measured)")
    a = ap.parse_args()
    build(a.assembly, a.prep, a.out, a.offset)
