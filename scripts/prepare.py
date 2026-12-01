"""SubRNAMod -> arrays the PanRM trainer reads, with a leakage-free split.

The published subset (subset_1001nt.parquet) splits site by site, so 89 % of its test positives have a training
positive of the same dataset within 500 nt: their 1001 nt windows overlap. This script re-splits it:

  * dataset = (Assembly, modType); inside a dataset, sites (positives and negatives) on the same Chrom and Strand
    closer than BLOCK_GAP nt form one block, so two sites in different blocks have disjoint windows;
  * whole blocks go to test (TEST_SHARE of the positives) or to one of N_FOLDS folds, greedily, biggest block first,
    to the part furthest below its target (positives first, negatives for negative-only blocks); a block with more
    positives than the whole test target only goes to a fold; ties are broken by a blake2b hash, so the split is
    deterministic;
  * pairID: every negative is attached to the nearest positive of its own block (-1 if its block has none), the
    stand-in for the positive/negative link the source files no longer carry;
  * ctx: the +-2 nt around the centre as a base-5 code, for context-matched pairing and the testctx_* metrics.

Outputs (OUT_DIR):
  seq_1001.npy     uint8 [rows, 1001], A C G T = 0 1 2 3, anything else 4; row order = the source parquet
  meta.parquet     row, ds, Assembly, modType, label, Chrom, Pos, Strand, Source, block, part, pairID, ctx
                   part: -1 = test, 0..N_FOLDS-1 = fold
  split_summary.tsv, prepare_report.json

usage: python prepare.py SRC_PARQUET OUT_DIR
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SRC, OUT_DIR = Path(sys.argv[1]), Path(sys.argv[2])
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = "SubRNAMod-block-v1"
WINDOW = 1001
BLOCK_GAP = WINDOW                 # sites >= 1001 nt apart have disjoint 1001 nt windows
TEST_SHARE = 0.2
N_FOLDS = 5
FLANK = 2
LUT = np.full(256, 4, dtype=np.uint8)
for i, b in enumerate("ACGT"):
    LUT[ord(b)] = i
    LUT[ord(b.lower())] = i
LUT[ord("U")] = LUT[ord("u")] = 3
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


# ---- metadata ------------------------------------------------------------------------------------------------
pf = pq.ParquetFile(SRC)
N = pf.metadata.num_rows
cols = ["Assembly", "modType", "label", "Chrom", "Pos", "Strand", "Source"]
meta = pq.read_table(SRC, columns=cols).to_pandas()
for c in ["Assembly", "modType", "Chrom", "Strand", "Source"]:
    meta[c] = meta[c].astype(str).astype("category")
meta["label"] = meta["label"].astype(np.int8)
meta["row"] = np.arange(N, dtype=np.int64)
meta["ds"] = (meta.Assembly.astype(str) + "__" + meta.modType.astype(str)).astype("category")
log(f"{N:,} rows, {meta.ds.nunique()} datasets")

# ---- sequences -> memmap, and the +-2 context code ---------------------------------------------------------------
seq_path = OUT_DIR / "seq_1001.npy"
X = np.lib.format.open_memmap(seq_path, mode="w+", dtype=np.uint8, shape=(N, WINDOW))
ctx = np.empty(N, dtype=np.int16)
mid = (WINDOW - 1) // 2
powers = 5 ** np.arange(2 * FLANK + 1)[::-1]
off = 0
bad_len = 0
for batch in pf.iter_batches(batch_size=50_000, columns=["Seq"]):
    seqs = batch.column("Seq").to_pylist()
    lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
    bad_len += int((lens != WINDOW).sum())
    if bad_len:
        raise SystemExit(f"rows near {off} are not {WINDOW} nt")
    enc = LUT[np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)].reshape(-1, WINDOW)
    X[off:off + len(enc)] = enc
    ctx[off:off + len(enc)] = (np.minimum(enc[:, mid - FLANK:mid + FLANK + 1], 4).astype(np.int64) * powers).sum(1)
    off += len(enc)
    if (off // 50_000) % 40 == 0:
        log(f"encoded {off:,}/{N:,}")
X.flush()
del X
meta["ctx"] = ctx
log(f"sequences written to {seq_path}")

# ---- blocks --------------------------------------------------------------------------------------------------------
meta = meta.sort_values(["ds", "Chrom", "Strand", "Pos"], kind="stable").reset_index(drop=True)
same = (meta.ds.values[1:] == meta.ds.values[:-1]) & (meta.Chrom.values[1:] == meta.Chrom.values[:-1]) & \
       (meta.Strand.values[1:] == meta.Strand.values[:-1])
gap = np.diff(meta.Pos.values)
new_block = np.concatenate([[True], ~(same & (gap < BLOCK_GAP))])
meta["block"] = np.cumsum(new_block) - 1
log(f"{meta.block.nunique():,} blocks")

# ---- greedy block assignment per dataset ---------------------------------------------------------------------------
blk = meta.groupby("block", sort=True).agg(ds=("ds", "first"), npos=("label", "sum"), n=("label", "size"),
                                           chrom=("Chrom", "first"), strand=("Strand", "first"), start=("Pos", "min"))
blk["nneg"] = blk.n - blk.npos
blk["h"] = [h64(f"{SEED}|{d}|{c}|{s}|{p}") for d, c, s, p in zip(blk.ds, blk.chrom, blk.strand, blk.start)]
share = np.array([TEST_SHARE] + [(1 - TEST_SHARE) / N_FOLDS] * N_FOLDS)   # parts: test, f0..f4
part_of_block = np.empty(len(blk), dtype=np.int8)
blk_index = {b: i for i, b in enumerate(blk.index)}
for ds, g in blk.groupby("ds", observed=True, sort=True):
    g = g.sort_values(["npos", "nneg", "h"], ascending=[False, False, True])
    tp, tn = share * g.npos.sum(), share * g.nneg.sum()
    cp, cn = np.zeros(len(share)), np.zeros(len(share))
    for b, npos, nneg in zip(g.index.values, g.npos.values, g.nneg.values):
        if npos:
            deficit = (tp - cp) / np.maximum(tp, 1e-9)
            if npos > tp[0]:                         # a block bigger than the whole test target goes to a fold
                deficit[0] = -np.inf
            j = int(np.argmax(deficit))
        else:
            j = int(np.argmax((tn - cn) / np.maximum(tn, 1e-9)))
        cp[j] += npos
        cn[j] += nneg
        part_of_block[blk_index[b]] = j - 1          # -1 = test, 0.. = fold
meta["part"] = part_of_block[np.searchsorted(blk.index.values, meta.block.values)]
log("blocks assigned")

# ---- pairID: nearest positive inside the block ---------------------------------------------------------------------
pair = np.full(len(meta), -1, dtype=np.int64)
lab = meta.label.values
pos_ = meta.Pos.values
rows = meta.row.values
bounds = np.flatnonzero(np.diff(meta.block.values)) + 1
starts = np.concatenate([[0], bounds])
stops = np.concatenate([bounds, [len(meta)]])
for a, b in zip(starts, stops):
    lp = np.flatnonzero(lab[a:b] == 1)
    if not len(lp):
        continue
    pp = pos_[a:b][lp]
    pair[a + lp] = rows[a:b][lp]                     # a positive is its own pair
    ln = np.flatnonzero(lab[a:b] == 0)
    if len(ln):
        q = pos_[a:b][ln]
        i = np.clip(np.searchsorted(pp, q), 1, len(pp) - 1) if len(pp) > 1 else np.zeros(len(q), dtype=np.int64)
        if len(pp) > 1:
            i = np.where(np.abs(pp[i - 1] - q) <= np.abs(pp[i] - q), i - 1, i)
        pair[a + ln] = rows[a:b][lp[i]]
meta["pairID"] = pair
log("pairs attached")

# ---- write + report ------------------------------------------------------------------------------------------------
meta = meta.sort_values("row").reset_index(drop=True)
meta[["row", "ds", "Assembly", "modType", "label", "Chrom", "Pos", "Strand", "Source", "block", "part", "pairID",
      "ctx"]].to_parquet(OUT_DIR / "meta.parquet", index=False)
summ = meta.groupby(["ds", "part", "label"], observed=True).size().unstack("label", fill_value=0)
summ.columns = ["neg", "pos"]
summ.to_csv(OUT_DIR / "split_summary.tsv", sep="\t")

# leakage check: test positives vs training positives of the same dataset, nearest distance on Chrom/Strand
m = meta[meta.label == 1]
near = tot = 0
for (ds, c, s), g in m.groupby(["ds", "Chrom", "Strand"], observed=True):
    te = g.Pos.values[g.part.values == -1]
    tr = np.sort(g.Pos.values[g.part.values != -1])
    tot += len(te)
    if len(te) and len(tr):
        i = np.searchsorted(tr, te)
        d = np.minimum(np.abs(tr[np.clip(i, 0, len(tr) - 1)] - te), np.abs(te - tr[np.clip(i - 1, 0, len(tr) - 1)]))
        near += int((d <= 500).sum())
per_ds = meta.groupby("ds", observed=True).apply(lambda g: pd.Series(dict(
    blocks_with_pos=int(g[g.label == 1].block.nunique()),
    test_pos=int(((g.part == -1) & (g.label == 1)).sum()),
    min_fold_pos=int(min(((g.part == k) & (g.label == 1)).sum() for k in range(N_FOLDS))),
    unpaired_neg_pct=round(100 * float(((g.label == 0) & (g.pairID < 0)).mean() / max((g.label == 0).mean(), 1e-9)), 1))),
    include_groups=False)
report = dict(rows=int(N), datasets=int(meta.ds.nunique()), blocks=int(meta.block.nunique()),
              test_pos_within_500nt_of_train_pos=f"{near}/{tot}",
              datasets_with_empty_test_or_fold=per_ds[(per_ds.test_pos == 0) | (per_ds.min_fold_pos == 0)].index.tolist(),
              unpaired_negatives_pct=round(100 * float(((meta.label == 0) & (meta.pairID < 0)).sum() / (meta.label == 0).sum()), 2),
              seconds=round(time.time() - t0))
per_ds.to_csv(OUT_DIR / "prepare_per_dataset.tsv", sep="\t")
json.dump(report, open(OUT_DIR / "prepare_report.json", "w"), indent=1)
log(json.dumps(report, indent=1))
