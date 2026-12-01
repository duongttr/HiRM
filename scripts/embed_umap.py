"""UMAP of three representations of the same test sites, for the embedding panel.

The three are the best methods by test AUPRC whose representation can be read without training anything new:

  HiRM         the 256-d vector `HiRM2.embed` hands the head, dumped by `panrm_train.py --dump_embed`
  SpliceBERT   the frozen 512-d feature the head sits on, from prep_h/splicebert
  RNA-FM       the frozen 1280-d feature, from prep_h/rnafm

EvoRMD is second on AUPRC but fine-tunes RNA-FM rather than freezing it, so its representation is not on
disk and would need a run of its own; RNA-FM takes the third slot and the choice is stated rather than
quietly made. All three are embedded on exactly the same rows, so the three panels differ only in the
representation.

usage: python scripts/embed_umap.py [--n 12000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figs"))

# the stores are not named consistently: rnafm sits at prep_h/rnafm, splicebert at prep_h/fm_splicebert
FM = {"SpliceBERT": ("fm_splicebert", "splicebert"), "RNA-FM": ("rnafm", "fm_rnafm")}


def store_dir(names):
    for n in names:
        if (ROOT / "prep_h" / n / "feats.npy").exists():
            return n
    return None


def fm_features(store, rows):
    """the frozen features of `rows`, looked up through the store's rowmap"""
    d = ROOT / "prep_h" / store
    rowmap = np.load(d / "rowmap.npy", mmap_mode="r")
    feats = np.load(d / "feats.npy", mmap_mode="r")
    # rowmap maps a meta row id to its index in feats; -1 where the store has no feature
    idx = np.asarray(rowmap)[rows]
    ok = idx >= 0
    out = np.full((len(rows), feats.shape[1]), np.nan, dtype=np.float32)
    order = np.argsort(idx[ok])                      # mmap likes sorted reads
    sel = np.where(ok)[0][order]
    out[sel] = np.asarray(feats[idx[ok][order]], dtype=np.float32)
    return out, ok


def main():
    import umap
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000, help="sites to embed, sampled over the 88 pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs_h/P/final/umap.parquet")
    a = ap.parse_args()

    d = pd.read_parquet(ROOT / "runs_h/P/final/embed_test.parquet")
    if a.n and len(d) > a.n:
        d = d.sample(a.n, random_state=a.seed).reset_index(drop=True)
    rows = d.row.to_numpy()
    zcols = [c for c in d.columns if c.startswith("z")]
    reps = {"HiRM": (d[zcols].to_numpy(np.float32), np.ones(len(d), bool))}
    for name, names in FM.items():
        store = store_dir(names)
        if store:
            reps[name] = fm_features(store, rows)
            print(f"  {name}: prep_h/{store}, {int(reps[name][1].sum()):,} of {len(rows):,} rows "
                  f"have a feature", flush=True)
        else:
            print(f"  {name}: no store at any of {names}, skipped")

    out = d[["row", "ds", "label"]].copy()
    out["mod"] = [x.split("__")[1] for x in out.ds]
    out["assembly"] = [x.split("__")[0] for x in out.ds]
    for name, (Z, ok) in reps.items():
        Z = Z[ok]
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
        emb = umap.UMAP(n_neighbors=25, min_dist=0.1, metric="euclidean",
                        random_state=a.seed).fit_transform(Z)
        out[f"{name}_x"] = np.nan
        out[f"{name}_y"] = np.nan
        out.loc[ok, f"{name}_x"] = emb[:, 0]
        out.loc[ok, f"{name}_y"] = emb[:, 1]
        print(f"  {name}: UMAP done on {Z.shape}", flush=True)
    out.to_parquet(ROOT / a.out, index=False)
    print(f"wrote {a.out}  {out.shape}")


if __name__ == "__main__":
    main()
