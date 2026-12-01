"""What the modification itself does to the fold: the same window folded with and without it.

Figure 7a and 7b say where a modified base sits -- unpaired, in a hairpin loop. They do not say what the
modification DOES there, and that is the question StructRMDB (Zhang et al., Comput Struct Biotechnol J 27,
5493-5502, 2025) is built around: predict the secondary structure of the sequence twice, once as plain RNA
and once with the modified base's own thermodynamic parameters, and compare.

ViennaRNA 2.6+ carries those parameters for four of our sixteen modifications -- m6A, pseudouridine,
inosine and dihydrouridine -- as soft constraints (`fold_compound.sc_mod_*`). This script applies them at
the centre of the same 201 nt window the model reads, for every test site of those four modifications
inside the structure scope (`style.INTRONLESS`), and records

  dmfe_mod   MFE(with the modification) - MFE(plain), kcal/mol; positive = the modification destabilises
  bp_dist    base-pair distance between the two MFE structures; 0 = the fold is unchanged
  paired     whether the site is paired in the PLAIN fold
  elem       the loop element it sits in, from the probe

The control sites are folded the same way, so the comparison is not only modified-site-to-itself: a control
is an unmodified base of the same nucleotide in the same pair, and applying the parameters to it asks what
the modification WOULD have done had it been there.

usage: python scripts/structure_modfold.py [--jobs 24] [--sites 0]
       --sites 0 takes every site in scope; a positive value samples that many per pair.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figs"))

WIN, HALF = 201, 100
CENTRE_1001 = (1001 - 1) // 2
LETTERS = np.array(list("ACGUN"))
OUT = "runs_h/structure/modfold.parquet"

# ViennaRNA's own parameter sets. The other twelve modifications have none, which is why this panel is about
# four of them and says so rather than quietly covering the rest with m6A's numbers.
MODFN = {"m6A": "sc_mod_m6A", "Y": "sc_mod_pseudouridine",
         "I": "sc_mod_inosine", "D": "sc_mod_dihydrouridine"}

_X = None


def _init(path):
    global _X
    _X = np.load(path, mmap_mode="r")
    import RNA                                      # noqa: F401


def _one(task):
    import RNA
    row, mod = task
    w = _X[row, CENTRE_1001 - HALF: CENTRE_1001 + HALF + 1]
    if (w == 4).any():
        return None
    s = "".join(LETTERS[w])
    st0, m0 = RNA.fold_compound(s).mfe()
    fc = RNA.fold_compound(s)
    getattr(fc, MODFN[mod])([HALF + 1])             # 1-based position of the modified base
    st1, m1 = fc.mfe()
    return dict(row=int(row), paired=st0[HALF] != ".", mfe_plain=float(m0), mfe_mod=float(m1),
                dmfe_mod=float(m1 - m0), bp_dist=int(RNA.bp_distance(st0, st1)))


def main(jobs, sites, out):
    import common
    from multiprocessing import Pool

    d, _ = common.structure()
    d = d[d.modType.isin(MODFN)].copy()
    if sites:
        d = d.groupby(["ds", "label"], group_keys=False).head(sites)
    print(f"{len(d):,} windows over {d.ds.nunique()} pairs and {d.modType.nunique()} modifications "
          f"({int((d.label == 1).sum()):,} modified, {int((d.label == 0).sum()):,} control)")

    tasks = list(zip(d.row.to_numpy(), d.modType.astype(str).to_numpy()))
    seq = str(ROOT / "prep_h" / "seq_1001.npy")
    with Pool(jobs, initializer=_init, initargs=(seq,)) as p:
        got = [r for r in p.imap(_one, tasks, chunksize=32) if r is not None]
    t = pd.DataFrame(got).set_index("row")
    k = d.set_index("row")
    t = t.join(k[["ds", "modType", "label", "elem", "up_site", "tier"]]).reset_index()
    t.to_parquet(ROOT / out, index=False)
    print(f"wrote {out}: {len(t):,} rows")

    for lab in (1, 0):
        g = t[t.label == lab]
        print(f"\n--- {'modified' if lab else 'control'} sites")
        print(g.groupby(["modType", "paired"]).agg(n=("bp_dist", "size"),
                                                   changed=("bp_dist", lambda s: (s > 0).mean()),
                                                   mean_dmfe=("dmfe_mod", "mean")).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("--sites", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.exit(main(a.jobs, a.sites, a.out))
