"""Secondary structure at modification sites, for figure 6.

Scope. Only the assemblies in `figs/style.INTRONLESS`, where a 1,001 nt genomic window is also the transcript,
so a fold of that window is a fold of something the cell actually makes. The set is 11 assemblies and 25
species-modification pairs; 6 of the 11 (2 bacteria, 3 archaea, S. cerevisiae) are unarguable and the other 5
(4 fungi, 1 ciliate) have few, short introns. The probe records which tier a row came from so the figure can
show that the result does not depend on the arguable half.

What is folded. A 201 nt window centred on the site -- the model's own `--window 201`, and the in-silico
mutagenesis showed the model ignores everything beyond +-100 nt, so this is the span the prediction is a
function of. Folding the full 1,001 nt would measure a different object from the one the model sees.

What is written, per row:
  up_site        unpaired probability of the modified base itself, from the partition function
  up_w5, up_w21  mean unpaired probability over +-2 and +-10 nt (the local accessibility of the site)
  mfe            minimum free energy of the 201 nt window, kcal/mol
  elem           loop element the site sits in, in the MFE structure: s stem, h hairpin, i interior,
                 m multiloop, f 5' exterior, t 3' exterior   (forgi)
  prof           the +-50 nt unpaired-probability profile, written to a separate .npy in row order

usage: python scripts/structure_probe.py [--cap 4000] [--jobs 24] [--out runs_h/structure]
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

WIN = 201                       # nt folded, centred on the site
HALF = WIN // 2
PROF = 50                       # +-PROF nt of profile kept per row
CENTRE_1001 = (1001 - 1) // 2   # the site's index in seq_1001.npy -- the same expression panrm_train.py uses
LETTERS = np.array(list("ACGUN"))

# the 6 assemblies whose intronlessness is not arguable; the other 5 in style.INTRONLESS have few, short introns
CORE = {"ASM584v2", "ASM676v1", "ASM996v1", "ASM15120v2", "ASM27560v1", "sacCer3"}

_X = None


def _seq(row: int) -> str | None:
    w = _X[row, CENTRE_1001 - HALF: CENTRE_1001 + HALF + 1]
    if (w == 4).any():          # an N anywhere in the window: ViennaRNA would treat it as unpairable
        return None
    return "".join(LETTERS[w])


def _one(row: int):
    import RNA
    s = _seq(row)
    if s is None:
        return None
    fc = RNA.fold_compound(s)
    struct, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    # bpp() is a 1-indexed upper triangle, bpp[i][j] for i < j; row 0 and column 0 are unused. A base's
    # pairing probability is its row sum plus its column sum, so the unpaired probability is one minus that.
    B = np.asarray(fc.bpp(), dtype=np.float64)
    paired = B.sum(axis=0) + B.sum(axis=1)
    up = np.clip(1.0 - paired[1:], 0.0, 1.0)
    c = HALF                    # 0-based centre
    elem = _element(struct, c)
    return (float(up[c]), float(up[c - 2:c + 3].mean()), float(up[c - 10:c + 11].mean()),
            float(mfe), elem, up[c - PROF:c + PROF + 1].astype(np.float16))


def _element(struct: str, c0: int) -> str:
    """The loop element the centre sits in, as forgi names it, reduced to its first letter."""
    import forgi.graph.bulge_graph as fgb
    bg = fgb.BulgeGraph.from_dotbracket(struct)
    name = bg.get_node_from_residue_num(c0 + 1)     # forgi is 1-indexed
    return name[0]


def _init(path):
    global _X
    _X = np.load(path, mmap_mode="r")
    import RNA                                      # noqa: F401  -- warm the import in the worker


def main():
    import style
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=4000, help="rows per (pair, label); 0 = no cap")
    ap.add_argument("--jobs", type=int, default=min(24, os.cpu_count() or 1))
    ap.add_argument("--out", default="runs_h/structure")
    ap.add_argument("--data", default="prep_h")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(ROOT / a.data / "meta.parquet",
                           columns=["row", "ds", "Assembly", "modType", "label", "part"])
    sel = meta[(meta.part == -1) & (meta.Assembly.isin(style.INTRONLESS))].copy()
    if a.cap:
        # cap per (pair, label) by picking positional indices -- groupby.apply would move the grouping
        # columns onto the index and lose `ds` from the frame
        rng = np.random.default_rng(a.seed)
        take = []
        for _, idx in sel.groupby(["ds", "label"], observed=True).indices.items():
            take.append(idx if len(idx) <= a.cap else rng.choice(idx, a.cap, replace=False))
        sel = sel.iloc[np.sort(np.concatenate(take))]
    sel = sel.sort_values("row").reset_index(drop=True)
    sel["tier"] = np.where(sel.Assembly.isin(CORE), "core", "extended")
    print(f"{len(sel):,} rows over {sel.ds.nunique()} pairs "
          f"({int((sel.label == 1).sum()):,} positives), {a.jobs} workers", flush=True)

    rows = sel.row.to_numpy()
    t0 = time.time()
    import multiprocessing as mp
    with mp.Pool(a.jobs, initializer=_init, initargs=(ROOT / a.data / "seq_1001.npy",)) as pool:
        res = []
        for i, r in enumerate(pool.imap(_one, rows, chunksize=16), 1):
            res.append(r)
            if i % 2000 == 0:
                el = time.time() - t0
                print(f"  {i:,}/{len(rows):,}  {el/60:.1f} min  eta {(el/i*(len(rows)-i))/60:.1f} min",
                      flush=True)

    ok = np.array([r is not None for r in res])
    keep = sel[ok].reset_index(drop=True)
    vals = [r for r in res if r is not None]
    keep["up_site"] = [v[0] for v in vals]
    keep["up_w5"] = [v[1] for v in vals]
    keep["up_w21"] = [v[2] for v in vals]
    keep["mfe"] = [v[3] for v in vals]
    keep["elem"] = [v[4] for v in vals]
    prof = np.stack([v[5] for v in vals])
    keep.drop(columns=["part"]).to_parquet(out / "probe.parquet", index=False)
    np.save(out / "profile.npy", prof)
    print(f"wrote {out/'probe.parquet'}  {len(keep):,} rows "
          f"({int(ok.sum()) - len(keep)} dropped), profile {prof.shape}")
    print(f"  skipped for an N in the window: {int((~ok).sum()):,}")
    print(f"  total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
