"""Does the model's representation of a site carry the phylogeny? The whole sensitivity curve, not one number.

The question supplementary S20 asks: two species that both carry modification m, how similar are the model's
representations of their sites, and does that similarity track how long ago the two species diverged?

Everything is computed WITHIN a modification, and the y axis is centred within it too. Across modifications
a species' representation moves mostly with which modifications it carries, so a pooled comparison would be
measuring the benchmark's composition. Inside one modification the modification level of the head is
identical for the two species being compared and what is left is the species.

**Why a curve and not a number.** A species' position is estimated as the centroid of its sites for that
modification, and a centroid built from 30 sites is mostly noise. Noise in an estimate attenuates a
correlation towards zero, so the coefficient depends on how many sites a cell must have before it is used:
-0.10 at 20 sites, -0.40 at 50, -0.53 at 200, -0.64 at 400 and flat from there. That shape is the signature
of attenuation and not of selection -- a threshold chosen to flatter the result would spike and then wander,
not rise monotonically and plateau. The cost is coverage: at 400 sites only 5 modifications and 29 cells
survive. The curve is the honest object; the headline uses MIN_SITES, declared here rather than chosen after
looking.

**The homology control has to be matched, and it was not in this file's first version.** Two close species
share homologous sites, and a representation that is similar because the sequences are nearly identical
would not be evidence that the model learned anything about phylogeny. Dropping those sites, however, also
drops cells below the minimum, so an unmatched comparison silently turns the control into a higher
threshold: it read -0.55 against -0.10 and looked like a large effect of homology when it was a large
effect of cell size. Scored on IDENTICAL cells the two agree to about 0.01 -- the correlation is not
homology in disguise.

**Mantel, because the species pairs are not independent.** They come from one tree, so a P that assumes 248
independent observations is wrong. Species labels are permuted within each modification, 20,000 times.

Outputs, all under runs_h/P/final/:
  embed_phylo_curve.csv     the threshold curve, with Mantel at each step
  embed_phylo_matched.csv   the matched homology control
  embed_phylo_pairs.csv     every species pair at MIN_SITES, which is what S20 draws
  embed_phylo_variants.csv  other distances (pairwise cosine, energy), for the record

usage: python scripts/embed_phylo.py [--src runs_h/P/final/embed_test_5k.parquet]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "figs"))

MIN_SITES = 200             # the headline threshold, declared before the curve was looked at
STEPS = (20, 50, 100, 200, 400, 800, 1600)
NPERM = 20000
OUTDIR = "runs_h/P/final"


def cells(sp, mod, keep, min_sites):
    """{(species, modification): row indices} for the cells with at least `min_sites` kept sites"""
    g = pd.DataFrame(dict(sp=sp, mod=mod))[keep]
    out = {}
    for k, ix in g.groupby(["sp", "mod"]).groups.items():
        ix = np.asarray(ix)
        if len(ix) >= min_sites:
            out[k] = ix
    return out


def pairs(Z, cm, lut):
    """one row per (modification, species pair): centroid cosine and divergence"""
    rows = []
    for m in sorted({k[1] for k in cm}):
        sps = sorted(k[0] for k in cm if k[1] == m)
        for i, a in enumerate(sps):
            for b in sps[i + 1:]:
                mya = lut.get(frozenset((a, b)))
                if mya is None:
                    continue
                ca = Z[cm[(a, m)]].mean(0); ca /= np.linalg.norm(ca)
                cb = Z[cm[(b, m)]].mean(0); cb /= np.linalg.norm(cb)
                rows.append(dict(modification=m, a=a, b=b, n_a=len(cm[(a, m)]), n_b=len(cm[(b, m)]),
                                 cosine=float(ca @ cb), mya=mya))
    return pd.DataFrame(rows)


def within(t):
    """(rho, P) of the within-modification relation: both axes centred inside their modification"""
    if len(t) < 10:
        return np.nan, np.nan
    c = t.cosine - t.groupby("modification").cosine.transform("mean")
    y = t.mya - t.groupby("modification").mya.transform("mean")
    r = spearmanr(y, c)
    return float(r.statistic), float(r.pvalue)


def mantel(t, lut, nperm=NPERM, seed=0):
    """species labels permuted within each modification; statistic is the within-modification rho"""
    rng = np.random.default_rng(seed)
    blocks = []
    for m, g in t.groupby("modification"):
        sps = sorted(set(g.a) | set(g.b))
        k = {s: i for i, s in enumerate(sps)}
        ia = np.array([k[x] for x in g.a])
        ib = np.array([k[x] for x in g.b])
        age = np.full((len(sps), len(sps)), np.nan)
        for i, x in enumerate(sps):
            for j, y in enumerate(sps):
                if i != j:
                    age[i, j] = lut.get(frozenset((x, y)), np.nan)
        blocks.append((ia, ib, age, g.cosine.values))

    def stat(perms):
        ys, cs = [], []
        for (ia, ib, age, v), pm in zip(blocks, perms):
            y = age[pm[ia], pm[ib]]
            ok = ~np.isnan(y)
            if ok.sum() < 3:
                continue
            ys.append(y[ok] - y[ok].mean())
            cs.append(v[ok] - v[ok].mean())
        return spearmanr(np.concatenate(ys), np.concatenate(cs)).statistic if ys else np.nan

    ident = [np.arange(b[2].shape[0]) for b in blocks]
    obs = stat(ident)
    hits = sum(abs(stat([rng.permutation(len(i)) for i in ident])) >= abs(obs) for _ in range(nperm))
    return obs, (hits + 1) / (nperm + 1)


def main(src, out_dir, min_sites, nperm):
    import common
    d = pd.read_parquet(os.path.join(ROOT, src))
    ds = common.datasets().set_index("ds")
    d["mod"] = d.ds.map(ds["mod"])
    d["sp"] = d.ds.map(ds.assembly)
    d = d[d.label == 1].reset_index(drop=True)
    Z = d[[f"z{i}" for i in range(256)]].values.astype(np.float32)
    _, lut = common.divergence()
    sp, mod = d.sp.values, d["mod"].values
    allrows = np.ones(len(d), bool)
    print(f"{len(d):,} modified sites, {d.sp.nunique()} species, {d['mod'].nunique()} modifications")

    # ---- the curve ---------------------------------------------------------------------------------------
    curve = []
    for k in STEPS:
        cm = cells(sp, mod, allrows, k)
        t = pairs(Z, cm, lut)
        r, p = within(t)
        mo, mp = mantel(t, lut, nperm) if len(t) >= 10 else (np.nan, np.nan)
        curve.append(dict(min_sites=k, cells=len(cm), species_pairs=len(t),
                          modifications=int(t.modification.nunique()) if len(t) else 0,
                          rho=r, p_spearman=p, p_mantel=mp))
        print(f"  >= {k:>4} sites: {len(cm):>3} cells, {len(t):>3} pairs, "
              f"{curve[-1]['modifications']:>2} mods, rho {r:+.4f}, Spearman P {p:.3g}, Mantel P {mp:.4g}")
    pd.DataFrame(curve).to_csv(os.path.join(ROOT, out_dir, "embed_phylo_curve.csv"), index=False)

    # ---- the matched homology control --------------------------------------------------------------------
    hom = pd.read_parquet(os.path.join(ROOT, out_dir, "homolog_f2.parquet"))
    flag = dict(zip(hom.row.values, hom.homolog_other.values))
    clean = np.array([not flag.get(r, False) for r in d.row.values])
    print(f"\nhomology control keeps {clean.sum():,} of {len(d):,} sites")
    rows = []
    for k in (100, min_sites):
        cm_clean = cells(sp, mod, clean, k)                 # cells with k non-homologous sites
        cm_all = {c: v for c, v in cells(sp, mod, allrows, 1).items() if c in cm_clean}
        ta, tc = pairs(Z, cm_all, lut), pairs(Z, cm_clean, lut)
        ra, pa = within(ta)
        rc, pc = within(tc)
        rows.append(dict(min_non_homologous=k, cells=len(cm_clean), species_pairs=len(ta),
                         modifications=int(ta.modification.nunique()),
                         rho_all_sites=ra, p_all_sites=pa, rho_clean=rc, p_clean=pc))
        print(f"  cells with >= {k} non-homologous sites: {len(cm_clean)} cells, {len(ta)} pairs, "
              f"{rows[-1]['modifications']} mods;  all sites rho {ra:+.4f}, non-homologous rho {rc:+.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, out_dir, "embed_phylo_matched.csv"), index=False)

    # ---- what S20 draws ----------------------------------------------------------------------------------
    cm = cells(sp, mod, allrows, min_sites)
    t = pairs(Z, cm, lut)
    t.to_csv(os.path.join(ROOT, out_dir, "embed_phylo_pairs.csv"), index=False)
    r, p = within(t)
    mo, mp = mantel(t, lut, nperm)
    print(f"\nheadline, >= {min_sites} sites: {len(t)} species pairs over {t.modification.nunique()} "
          f"modifications, within-modification rho {r:+.4f}, Spearman P {p:.3g}, Mantel P {mp:.4g}")
    print(f"wrote embed_phylo_curve.csv, embed_phylo_matched.csv, embed_phylo_pairs.csv under {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs_h/P/final/embed_test_5k.parquet")
    ap.add_argument("--out_dir", default=OUTDIR)
    ap.add_argument("--min", type=int, default=MIN_SITES)
    ap.add_argument("--nperm", type=int, default=NPERM)
    a = ap.parse_args()
    sys.exit(main(a.src, a.out_dir, a.min, a.nperm))
