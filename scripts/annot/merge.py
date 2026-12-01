"""The per-assembly feature files, stitched into one store the trainer can memory-map.

Writes into <out>:
  feats.npy   float32 [rows of meta.parquet, 41], RAW (not standardised): the model holds the standardiser as
              buffers, so hiding a feature group at training time (spec B.6) can set the real "missing" encoding --
              zeros plus annot_none -- rather than a standardised zero that means "average".
  cols.json   the column names, their group, and the three index sets the group dropout needs
  norm.npz    mean and sd over the TRAINING rows only (part >= 0); a constant column gets sd 1
  report.json coverage and the share of each region class, per assembly and overall

usage: python merge.py [--prep prep_h] [--out prep_h/annot]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import annot_features as AF

ANNOT_GROUPS = ("region", "ambig", "tx", "pos", "exon")      # hidden together by --annot_group_dropout


def main(prep, out):
    prep, out = Path(prep), Path(out)
    meta = pq.read_table(prep / "meta.parquet", columns=["row", "part"]).to_pandas()
    n = len(meta)
    feats = np.lib.format.open_memmap(out / "feats.npy", mode="w+", dtype=np.float32, shape=(n, len(AF.NAMES)))
    seen = np.zeros(n, bool)
    per = {}
    for p in sorted((out / "rows").glob("*.npz")):
        z = np.load(p)
        feats[z["row"]] = z["feat"]
        seen[z["row"]] = True
        per[p.stem] = int(len(z["row"]))
    if not seen.all():
        raise SystemExit(f"{int((~seen).sum()):,} rows have no annotation features: rerun annot_features.py "
                         f"for the missing assemblies")
    tr = meta.part.values >= 0
    mu = feats[tr].mean(0)
    sd = feats[tr].std(0)
    sd[sd < 1e-6] = 1.0
    np.savez(out / "norm.npz", mu=mu.astype(np.float32), sd=sd.astype(np.float32), n_train=int(tr.sum()))
    groups = [g for _, g in AF.COLS]
    cols = dict(names=AF.NAMES, groups=groups,
                block=[i for i, g in enumerate(groups) if g in ANNOT_GROUPS],
                none_col=AF.IDX["annot_none"],
                present_cols=[AF.IDX["annot_full"], AF.IDX["annot_gene_only"], AF.IDX["has_rep_tx"]])
    json.dump(cols, open(out / "cols.json", "w"), indent=1)
    region = {c: round(float(feats[:, AF.IDX[f"region_{c}"]].mean()), 4)
              for c in ["CDS", "5UTR", "3UTR", "ncRNA_exon", "intron", "antisense", "intergenic"]}
    report = dict(rows=n, features=len(AF.NAMES), assemblies=len(per), rows_per_assembly=per,
                  train_rows=int(tr.sum()), region=region,
                  with_rep_tx=round(float(feats[:, AF.IDX["has_rep_tx"]].mean()), 4),
                  annot_none=round(float(feats[:, AF.IDX["annot_none"]].mean()), 6))
    json.dump(report, open(out / "report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "rows_per_assembly"}, indent=1))
    feats.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="/CBBL/home/duongtt/rm_project/panrm/prep_h")
    ap.add_argument("--out", default="/CBBL/home/duongtt/rm_project/panrm/prep_h/annot")
    a = ap.parse_args()
    main(a.prep, a.out)
