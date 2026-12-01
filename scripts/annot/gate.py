"""The learned gate of a `--ann_gate` run, as the matrices you can read: the interpretation this design buys.

`softplus(g_glob + g_mod[m] + g_sp[s] + g_ds[d])` is the 41 numbers through which one pair reads its annotation
features. Because the gate sits AFTER standardisation, 0 means "read this feature as its average over the
training set", i.e. ignore it, and larger means "let more of it through".

READ IT DOWN A COLUMN, NEVER ACROSS A ROW. The gate is only identified up to a per-feature scale: multiplying
column j of the gate by c and dividing column j of `ann.0.weight` by c leaves the function unchanged, so
"which feature does this modification open widest" is not a question the gate can answer and the raw numbers
invite exactly that mistake. What survives the rescaling is the ratio between two pairs, or two modifications,
for the SAME feature -- so the file to read is `gate_by_modification_normalised.csv`, each column divided by
its mean over the modifications: 1.00 is "like the average modification", 1.4 is "lets 40 % more of this
feature through than other modifications do".

Summing the four levels is the same ANOVA decomposition the head uses, so each level answers a different
question:

  g_glob                     what every pair reads
  g_glob + g_mod[m]          what a modification reads, averaged over its species   <- the figure
  g_glob + ... + g_ds[d]     what one pair actually reads

Writes gate_global.csv, gate_by_modification.csv, gate_by_species.csv, gate_by_pair.csv into --out.

usage: python gate.py RUN_DIR [--out DIR] [--top 8]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main(run, out, top):
    run = Path(run)
    cfg = json.load(open(run / "config.json"))
    sd = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    if "g_glob" not in sd:
        raise SystemExit(f"{run} was not trained with --ann_gate: it has no gate")
    names = json.load(open(Path(cfg["annot"]) / "cols.json"))["names"]
    datasets = cfg["datasets"]
    assembly = [d.split("__")[0] for d in datasets]
    mods = sorted({d.split("__")[1] for d in datasets})
    species = sorted(set(assembly))

    sp = torch.nn.functional.softplus
    g0 = sd["g_glob"]
    gm, gs, gd = sd["g_mod.weight"], sd["g_sp.weight"], sd["g_ds.weight"]
    out = Path(out or run / "gate")
    out.mkdir(parents=True, exist_ok=True)

    pd.Series(sp(g0).numpy(), index=names, name="gate").round(4).to_csv(out / "gate_global.csv")
    by_mod = pd.DataFrame(sp(g0 + gm).numpy(), index=mods, columns=names)
    by_sp = pd.DataFrame(sp(g0 + gs).numpy(), index=species, columns=names)
    rows = [sp(g0 + gm[mods.index(d.split("__")[1])] + gs[species.index(a)] + gd[i]).numpy()
            for i, (d, a) in enumerate(zip(datasets, assembly))]
    by_pair = pd.DataFrame(rows, index=datasets, columns=names)
    norm = by_mod.div(by_mod.mean(axis=0), axis=1)        # the identifiable object: see the header
    pair_norm = by_pair.div(by_pair.mean(axis=0), axis=1)
    for name, df in (("gate_by_modification", by_mod), ("gate_by_species", by_sp), ("gate_by_pair", by_pair),
                     ("gate_by_modification_normalised", norm), ("gate_by_pair_normalised", pair_norm)):
        df.round(4).to_csv(out / f"{name}.csv")

    print(f"gate written to {out}\n")
    print(f"global gate (NOT comparable across features): min {sp(g0).min():.3f}  "
          f"median {sp(g0).median():.3f}  max {sp(g0).max():.3f}")
    spread = norm.max(axis=0) - norm.min(axis=0)
    print(f"spread across modifications, normalised per feature: median {spread.median():.3f}  "
          f"max {spread.max():.3f} on {spread.idxmax()}\n")
    print(f"=== each modification's {top} features, relative to the other modifications (1.00 = average) ===")
    for m in norm.index:
        r = norm.loc[m].sort_values(ascending=False)
        print(f"{m:7s} open  " + "  ".join(f"{k}:{v:.2f}" for k, v in r.head(top).items()))
    print()
    for m in norm.index:
        r = norm.loc[m].sort_values()
        print(f"{m:7s} shut  " + "  ".join(f"{k}:{v:.2f}" for k, v in r.head(top).items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="")
    ap.add_argument("--top", type=int, default=6)
    main(ap.parse_args().run, ap.parse_args().out, ap.parse_args().top)
