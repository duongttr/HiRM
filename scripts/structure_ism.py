"""Folding cost of every in-silico mutation, to put beside the effect the model gives it (figure 6 e, f).

For each site in the fine ISM sweep of a species-modification pair inside the structure scope, and for each
of the +-25 nt positions it mutates, this computes

  up        the unpaired probability of that position in the unmutated window (partition function)
  paired    whether that position is paired in the MFE structure of the unmutated window
  dmfe      mean over the three substitutions of  MFE(mutant) - MFE(original),  in kcal/mol

`dmfe` is averaged over the same three substitutions, in the same way, as `panrm_train.py --ism` averages
the logit change, so the two columns are the same experiment measured two ways: what the mutation costs the
fold, and what it costs the prediction.

The window is the 201 nt the model reads, so a mutation's folding cost is measured on exactly the sequence
whose prediction changed.

usage: python scripts/structure_ism.py [--jobs 24] [--sites 400]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figs"))

WIN = 201
HALF = WIN // 2
CENTRE_1001 = (1001 - 1) // 2
LETTERS = np.array(list("ACGUN"))

_X = None


def _init(path):
    global _X
    _X = np.load(path, mmap_mode="r")
    import RNA                                      # noqa: F401


def _one(task):
    """(row, offsets) -> per-offset (up, paired, dmfe), or None if the window holds an N"""
    import RNA
    row, offsets = task
    w = _X[row, CENTRE_1001 - HALF: CENTRE_1001 + HALF + 1]
    if (w == 4).any():
        return None
    s = "".join(LETTERS[w])
    fc = RNA.fold_compound(s)
    struct, mfe0 = fc.mfe()
    fc.exp_params_rescale(mfe0)
    fc.pf()
    B = np.asarray(fc.bpp(), dtype=np.float64)
    up = np.clip(1.0 - (B.sum(axis=0) + B.sum(axis=1))[1:], 0.0, 1.0)
    paired = np.array([c != "." for c in struct])

    out = np.full((len(offsets), 3), np.nan)
    letters = "ACGU"
    for k, off in enumerate(offsets):
        q = HALF + off
        if off == 0:
            out[k] = (up[q], paired[q], np.nan)      # the modified base itself is never mutated
            continue
        d = []
        for b in letters:
            if b == s[q]:
                continue
            m = s[:q] + b + s[q + 1:]
            d.append(RNA.fold(m)[1] - mfe0)
        out[k] = (up[q], paired[q], float(np.mean(d)))
    return out


def main():
    import style
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=min(24, os.cpu_count() or 1))
    ap.add_argument("--sites", type=int, default=400, help="sites per pair; 0 = all in the npz")
    ap.add_argument("--ism", default="runs_h/P/ism")
    ap.add_argument("--out", default="runs_h/structure")
    ap.add_argument("--data", default="prep_h")
    a = ap.parse_args()

    files = sorted((ROOT / a.ism).glob("ism_fine_*.npz"))
    jobs, meta = [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        ds = str(z["dataset"])
        asm = ds.split("__")[0]
        if asm not in style.INTRONLESS:
            continue
        if "rows" not in z:
            print(f"  {f.name}: no `rows` key -- written before the 2026-11-08 patch, skipped")
            continue
        rows = z["rows"]
        eff = z["effect"]
        flank = int(z["centre"])
        offs = np.arange(-flank, flank + 1)
        n = len(rows) if not a.sites else min(a.sites, len(rows))
        for i in range(n):
            jobs.append((int(rows[i]), offs))
            meta.append((ds, int(rows[i]), eff[i]))
    if not jobs:
        raise SystemExit("no ISM file in the structure scope carries `rows`")
    print(f"{len(jobs):,} sites over {len({m[0] for m in meta})} pairs, {a.jobs} workers", flush=True)

    t0 = time.time()
    import multiprocessing as mp
    with mp.Pool(a.jobs, initializer=_init, initargs=(ROOT / a.data / "seq_1001.npy",)) as pool:
        res = []
        for i, r in enumerate(pool.imap(_one, jobs, chunksize=2), 1):
            res.append(r)
            if i % 100 == 0:
                el = time.time() - t0
                print(f"  {i:,}/{len(jobs):,}  {el/60:.1f} min  eta {(el/i*(len(jobs)-i))/60:.1f} min",
                      flush=True)

    frames = []
    for (ds, row, eff), r in zip(meta, res):
        if r is None:
            continue
        flank = (len(eff) - 1) // 2
        frames.append(pd.DataFrame(dict(ds=ds, row=row, offset=np.arange(-flank, flank + 1),
                                        effect=eff, up=r[:, 0], paired=r[:, 1] > 0.5, dmfe=r[:, 2])))
    out = pd.concat(frames, ignore_index=True)
    (ROOT / a.out).mkdir(parents=True, exist_ok=True)
    out.to_parquet(ROOT / a.out / "ism_structure.parquet", index=False)
    print(f"wrote {ROOT / a.out / 'ism_structure.parquet'}  {len(out):,} rows "
          f"({sum(r is None for r in res)} sites dropped for an N), {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
