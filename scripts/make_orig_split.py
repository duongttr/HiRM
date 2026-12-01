"""SubRNAMod's own (published, site-level) split on the same rows as a homology split, for the benchmark's
"how much does the original split inflate the scores" comparison.

OUT/meta.parquet = IN/meta.parquet with part replaced by the source parquet's fold column (-1 = test, 0..4 = fold);
sequences, pairIDs, ctx and the conserved flag stay as they are, so every model sees the same rows and pairs and only
the split differs. OUT/seq_1001.npy links to IN's. OUT/nodedup.pt is an empty dedup cache for baselines.py: the
original split is evaluated as published, without cross-dataset dedup.

usage: python make_orig_split.py SRC_PARQUET IN_PREP OUT_PREP
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

src, inp, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
fold = pq.read_table(src, columns=["fold"]).column("fold").to_numpy().astype(np.int8)
meta = pd.read_parquet(inp / "meta.parquet")
if meta.row.max() >= len(fold):
    raise SystemExit(f"meta rows up to {meta.row.max()} but the source has {len(fold)} rows")
old = meta.part.values.copy()
meta["part"] = fold[meta.row.values]
meta.to_parquet(out / "meta.parquet", index=False)
seq = out / "seq_1001.npy"
if not seq.exists():
    os.symlink(os.path.realpath(inp / "seq_1001.npy"), seq)
torch.save(dict(keep={}, dropped={}, self_dropped={}, leak={}, leak_neg={}, homolog={}), out / "nodedup.pt")

pos = meta.label.values == 1
print(f"{len(meta):,} rows; test share of positives: homology {np.mean(old[pos] == -1):.3f}, original {np.mean(meta.part.values[pos] == -1):.3f}")
print(f"positives that change part: {np.mean(old[pos] != meta.part.values[pos]):.3f}")
