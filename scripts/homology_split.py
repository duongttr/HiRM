"""Homology-aware re-split of a prepare.py output: homologous sites land in the same part instead of being deleted.

prepare.py's blocks keep genomic neighbours together, but tRNA/rRNA sites (D, Y, Nm, m2G, ...) recur as near-identical
copies across loci and species; with a per-dataset block split the trainer's dedup then deletes most of their training
pairs. Here, per modification and across all species:

  * every positive's 41 nt core is compared with every other positive's core of the same modification (one-hot matmul
    on the GPU); each positive is linked to its top-K most similar others when they are within MM mismatches;
  * blocks linked by such an edge are merged, most similar edges first, unless the merged group would hold more than
    --cap of any dataset's positives (plain connected components percolate into one giant group); a group = genomic
    neighbours + their homologs in any species;
  * whole groups go to test or a fold, greedily, biggest first, to the part furthest below its per-dataset targets
    (weighted by the group's positives in each dataset); a group larger than a dataset's whole test target only goes
    to a fold; ties by hash;
  * conserved = the positive's group holds positives of 2 or more datasets (species) of the modification.

Top-K linking can miss an edge, so the trainer's dedup stays on as a safety net and reports what it still removes.

Outputs OUT_DIR/meta.parquet (IN meta + group, part replaced, conserved), a symlink to IN's seq_1001.npy, and
homology_report.json / homology_per_dataset.tsv / homology_top_groups.tsv.

usage: python homology_split.py IN_PREP OUT_PREP [--mm 8] [--topk 8]
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("inp")
p.add_argument("out")
p.add_argument("--mm", type=int, default=8)
p.add_argument("--topk", type=int, default=8)
p.add_argument("--cap", type=float, default=0.10, help="max share of any dataset's positives in one group")
args = p.parse_args()
CAP = args.cap
IN, OUT = Path(args.inp), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
SEED = "SubRNAMod-homology-v1"
TEST_SHARE, N_FOLDS = 0.2, 5
DEVICE = torch.device("cuda")
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)


meta = pd.read_parquet(IN / "meta.parquet")
meta["ds"] = meta.ds.astype(str)
meta["modType"] = meta.modType.astype(str)
X = np.load(IN / "seq_1001.npy", mmap_mode="r")
C = (X.shape[1] - 1) // 2
n_blocks = int(meta.block.max()) + 1
log(f"{len(meta):,} rows, {n_blocks:,} blocks")


def onehot(rows):
    order = np.argsort(rows)
    core = np.empty((len(rows), 41), dtype=np.uint8)
    core[order] = X[rows[order], C - 20:C + 21]
    t = torch.from_numpy(core).to(DEVICE).long()
    return F.one_hot(t.clamp(max=4), 5)[..., :4].reshape(len(rows), -1).half()


# ---- homolog edges between positives, per modification ------------------------------------------------------------
edges_a, edges_b, edges_s = [], [], []
need = 41 - args.mm
for mod, g in meta[meta.label == 1].groupby("modType"):
    rows = g.row.values
    blk = g.block.values
    Q = onehot(rows)
    n = len(rows)
    k = min(args.topk + 1, n)
    q_tile, p_tile = 8192, 65536
    n_edges = 0
    for i in range(0, n, q_tile):
        q = Q[i:i + q_tile]
        best_v = torch.full((len(q), k), -1.0, device=DEVICE, dtype=torch.float16)
        best_i = torch.zeros((len(q), k), device=DEVICE, dtype=torch.long)
        for j in range(0, n, p_tile):
            s = q @ Q[j:j + p_tile].T
            if j < i + len(q) and i < j + s.shape[1]:          # mask self matches on the diagonal
                r = torch.arange(len(q), device=DEVICE)
                c = r + i - j
                ok = (c >= 0) & (c < s.shape[1])
                s[r[ok], c[ok]] = -1
            v, ix = torch.topk(s, min(k, s.shape[1]), dim=1)
            cat_v, cat_i = torch.cat([best_v, v], 1), torch.cat([best_i, ix + j], 1)
            top = torch.topk(cat_v, k, dim=1)
            best_v, best_i = top.values, torch.gather(cat_i, 1, top.indices)
        keep = best_v >= need
        a = (torch.arange(len(q), device=DEVICE)[:, None] + i).expand_as(best_i)[keep].cpu().numpy()
        b = best_i[keep].cpu().numpy()
        sc = best_v[keep].float().cpu().numpy().astype(np.int8)
        cross = blk[a] != blk[b]
        edges_a.append(blk[a][cross]); edges_b.append(blk[b][cross]); edges_s.append(sc[cross])
        n_edges += int(cross.sum())
    log(f"{mod:6s} {n:>9,} positives, {n_edges:,} cross-block homolog edges")
    del Q
    torch.cuda.empty_cache()

# capped merging: plain connected components percolate (single linkage chained 958k m6A sites of 10 species into one
# group, and whole rRNAs of all species into one), so blocks are merged along the most similar edges first and a merge
# is refused when the group would hold more than CAP of any dataset's positives. Refused edges are left to the
# trainer's dedup, which reports what it drops.
ea, eb, es = np.concatenate(edges_a), np.concatenate(edges_b), np.concatenate(edges_s)
lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
key = lo.astype(np.int64) * n_blocks + hi
order = np.lexsort((key, -es.astype(np.int16)))
key, es = key[order], es[order]
first = np.unique(key, return_index=True)[1]
first.sort()
ua, ub, us = (key[first] // n_blocks).astype(np.int64), (key[first] % n_blocks).astype(np.int64), es[first]
log(f"{len(ua):,} distinct block pairs linked by homology")

blk_meta = meta[meta.label == 1].groupby("block").agg(ds=("ds", "first"), npos=("label", "size"))
ds_pos_all = meta[meta.label == 1].groupby("ds").size()
cap = (CAP * ds_pos_all).clip(lower=1).to_dict()
parent = np.arange(n_blocks)
counts = {b: {d: n} for b, d, n in zip(blk_meta.index.values, blk_meta.ds.values, blk_meta.npos.values)}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


merged = refused = 0
for a_, b_ in zip(ua, ub):
    ra, rb = find(a_), find(b_)
    if ra == rb:
        continue
    ca, cb = counts.get(ra, {}), counts.get(rb, {})
    if any(ca.get(d, 0) + n > cap[d] for d, n in cb.items()):
        refused += 1
        continue
    if len(ca) < len(cb):
        ra, rb, ca, cb = rb, ra, cb, ca
    for d, n in cb.items():
        ca[d] = ca.get(d, 0) + n
    counts[ra] = ca
    counts.pop(rb, None)
    parent[rb] = ra
    merged += 1
roots = np.array([find(b) for b in range(n_blocks)])
_, group_of_block = np.unique(roots, return_inverse=True)
n_groups = int(group_of_block.max()) + 1
meta["group"] = group_of_block[meta.block.values]
log(f"{n_groups:,} groups (from {n_blocks:,} blocks): {merged:,} merges, {refused:,} refused by the {CAP:.0%} cap")

# ---- group composition and assignment ------------------------------------------------------------------------------
gd = meta.groupby(["group", "ds"]).label.agg(npos="sum", n="size").reset_index()
gd["nneg"] = gd.n - gd.npos
tot = gd.groupby("group").agg(npos=("npos", "sum"), nneg=("nneg", "sum"), nds=("ds", "nunique"))
tot["h"] = [int.from_bytes(hashlib.blake2b(f"{SEED}|{g}".encode(), digest_size=8).digest(), "little") for g in tot.index]
tot = tot.sort_values(["npos", "nneg", "h"], ascending=[False, False, True])

share = np.array([TEST_SHARE] + [(1 - TEST_SHARE) / N_FOLDS] * N_FOLDS)
ds_list = sorted(meta.ds.unique())
di = {d: i for i, d in enumerate(ds_list)}
ds_pos = meta[meta.label == 1].groupby("ds").size().reindex(ds_list).fillna(0).values
ds_neg = meta[meta.label == 0].groupby("ds").size().reindex(ds_list).fillna(0).values
tp, tn = np.outer(ds_pos, share), np.outer(ds_neg, share)
cp, cn = np.zeros_like(tp), np.zeros_like(tn)
gd = gd.sort_values("group", kind="stable").reset_index(drop=True)
g_ds, g_pos, g_neg = gd.ds.map(di).values, gd.npos.values, gd.nneg.values
g_start = np.searchsorted(gd.group.values, np.arange(n_groups), side="left")
g_stop = np.searchsorted(gd.group.values, np.arange(n_groups), side="right")
part_of_group = {}
for g, npos in zip(tot.index.values, tot.npos.values):
    sl = slice(g_start[g], g_stop[g])
    idx, gp, gn = g_ds[sl], g_pos[sl], g_neg[sl]
    if npos:
        score = (gp[:, None] * (tp[idx] - cp[idx]) / np.maximum(tp[idx], 1e-9)).sum(0)
        if (gp > tp[idx, 0]).any():
            score[0] = -np.inf
    else:
        score = (gn[:, None] * (tn[idx] - cn[idx]) / np.maximum(tn[idx], 1e-9)).sum(0)
    j = int(np.argmax(score))
    cp[idx, j] += gp
    cn[idx, j] += gn
    part_of_group[g] = j - 1
meta["part"] = np.array([part_of_group[g] for g in range(n_groups)], dtype=np.int8)[meta.group.values]
nds_pos = gd[gd.npos > 0].groupby("group").ds.nunique()
meta["conserved"] = (meta.label == 1) & (meta.group.map(nds_pos).fillna(0).values >= 2)
log("groups assigned")

# ---- write + report ------------------------------------------------------------------------------------------------
meta.to_parquet(OUT / "meta.parquet", index=False)
if not (OUT / "seq_1001.npy").exists():
    os.symlink((IN / "seq_1001.npy").resolve(), OUT / "seq_1001.npy")
pos = meta[meta.label == 1]
per = pos.groupby("ds").agg(positives=("row", "size"), groups=("group", "nunique"),
                            test_pos=("part", lambda s: int((s == -1).sum())),
                            conserved_pct=("conserved", lambda s: round(100 * s.mean(), 1)))
per["min_fold_pos"] = [int(min((g.part == k).sum() for k in range(N_FOLDS))) for _, g in pos.groupby("ds")]
per["largest_group_pct"] = pos.groupby(["ds", "group"]).size().groupby("ds").max().div(per.positives).mul(100).round(1)
per["test_pct"] = (100 * per.test_pos / per.positives).round(1)
per.to_csv(OUT / "homology_per_dataset.tsv", sep="\t")
top_ids = tot.npos.nlargest(30).index
top = gd[gd.group.isin(top_ids) & (gd.npos > 0)].groupby("group").agg(npos=("npos", "sum"), datasets=("ds", lambda s: ",".join(sorted(s)))).sort_values("npos", ascending=False)
top["part"] = [part_of_group[g] for g in top.index]
top.to_csv(OUT / "homology_top_groups.tsv", sep="\t")
report = dict(rows=len(meta), blocks=n_blocks, groups=int(n_groups), mm=args.mm, topk=args.topk, cap=CAP,
              merges=merged, merges_refused=refused,
              conserved_positives_pct=round(100 * float(pos.conserved.mean()), 2),
              datasets_empty_test_or_fold=per[(per.test_pos == 0) | (per.min_fold_pos == 0)].index.tolist(),
              datasets_test_pct_outside_10_30=per[(per.test_pct < 10) | (per.test_pct > 30)].index.tolist(),
              datasets_largest_group_over_30pct=per[per.largest_group_pct > 30].index.tolist(),
              seconds=round(time.time() - t0))
json.dump(report, open(OUT / "homology_report.json", "w"), indent=1)
log(json.dumps(report, indent=1))
print(per.sort_values("largest_group_pct", ascending=False).head(15).to_string())
print(top.head(10).to_string())
