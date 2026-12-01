"""UMAP of the model's own representation of every modified test site, cached for figure 4e.

`panrm_train.py --dump_embed` wrote `runs_h/P/final/embed_test.parquet`: the 256-d vector `HiRM2.embed`
hands the head, for all 20,359 held-out rows of the final model, with the pair and the label beside it.
This script embeds the MODIFIED ones -- 7,832 rows over all 88 species-modification pairs -- and writes the
coordinates, so the figure never runs UMAP at render time.

**Positives only, and the restriction is the point.** Supplementary S16 embeds positives and negatives
together and reports that a site's 25 nearest neighbours share its modification only 34 % of the time. That
is a true statement about a cloud whose majority are negatives, and negatives of different pairs look alike
to a model trained to tell modified from unmodified: including them asks "is this site modified", which is
the task, and buries "which modification is this". On the modified sites alone the same count is 63 % for
the modification and 71 % for the chemical class, against 19 % expected if the classes were spread at
random. The two numbers do not contradict each other; they are different questions, and S16's is the one
about the task.

The neighbour counts are computed in the 2-D map the figure draws, not in the 256-d space, so they describe
that picture. UMAP is a layout and not a measurement: distances between clusters carry no meaning, and a
different seed gives a different arrangement of the same groups. Figure 4f is where the claim is tested,
on a quantity that has no seed.

It also writes the table supplementary S20 tests: for every modification, the cosine between the centroids
of the sites of two SPECIES that both carry it, beside the TimeTree age of that species pair. Within one
modification the comparison is clean -- the modification, and therefore everything the modification level of
the head contributes, is identical across the species being compared -- which is the same design figure 4b
uses for donors.

usage: python scripts/embed_sites.py [--n 0] [--seed 0] [--src ...]
       --n 0 keeps every modified site in the dump; a positive value samples that many, stratified by
       modification.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "figs"))

SRC = "runs_h/P/final/embed_test_5k.parquet"
OUT = "runs_h/P/final/embed_sites.csv"
SPP = "runs_h/P/final/embed_species.csv"
K = 25                      # neighbours counted, matching supplementary S16
MIN_SITES = 20              # a centroid under this many sites is noise, not a species' position
DRAW_CAP = 1000             # sites per pair the figure DRAWS; the layout and the statistics use them all
NPERM = 2000                # permutations of the class labels, for the macro null


def main(n, seed, src, out):
    import common
    import style

    d = pd.read_parquet(os.path.join(ROOT, src))
    d["mod"] = d.ds.map(common.datasets().set_index("ds")["mod"])
    d = d[d.label == 1].reset_index(drop=True)
    if n:
        d = (d.groupby("mod", group_keys=False)
               .apply(lambda g: g.sample(min(len(g), max(1, n // d["mod"].nunique())), random_state=seed))
               .reset_index(drop=True))
    Z = d[[f"z{i}" for i in range(256)]].values.astype(np.float32)
    cls = np.array([style.MOD_OF_CLASS[m] for m in d["mod"]])
    print(f"{len(d):,} modified test sites, {d.ds.nunique()} pairs, {d['mod'].nunique()} modifications")

    import umap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Y = umap.UMAP(n_neighbors=K, min_dist=0.25, metric="cosine", random_state=seed).fit_transform(Z)

    # ---- how well the classes separate, in a form that does not move with the sampling cap -------------
    # The plain (micro) fraction does move with it, and badly: it reads 0.70 on a 150-per-pair sample and
    # 0.86 on a 5,000-per-pair one, not because the map changed but because the bigger sample is more
    # unbalanced -- m6A goes from 23 % to 48 % of the points, so a random neighbour is more often the same
    # class. The macro version, the mean over classes of each class's own fraction, reads 0.65 / 0.63 /
    # 0.63 / 0.64 / 0.65 across that whole range. It is the number worth quoting.
    from sklearn.neighbors import NearestNeighbors
    _, ind = NearestNeighbors(n_neighbors=K + 1).fit(Y).kneighbors(Y)
    per = np.array([np.mean(cls[ind[i, 1:]] == cls[i]) for i in range(len(Y))])
    nb_cls = float(per.mean())
    nb_macro = float(pd.Series(per).groupby(cls).mean().mean())
    nb_mod = float(np.mean([np.mean(d["mod"].values[ind[i, 1:]] == d["mod"].values[i])
                            for i in range(len(Y))]))
    chance = float(pd.Series(cls).value_counts(normalize=True).pow(2).sum())
    rng2 = np.random.default_rng(seed)
    null = []
    for _ in range(NPERM):
        p = rng2.permutation(cls)
        pe = np.array([np.mean(p[ind[i, 1:]] == p[i]) for i in range(len(Y))])
        null.append(pd.Series(pe).groupby(p).mean().mean())
    null = np.asarray(null)
    macro_p = float(((null >= nb_macro).sum() + 1) / (NPERM + 1))
    print(f"{K} nearest neighbours share the chemical class: micro {nb_cls:.3f} (chance {chance:.3f}), "
          f"MACRO {nb_macro:.3f} (permuted labels {null.mean():.3f}, P = {macro_p:.4g}); "
          f"the modification {nb_mod:.3f}")

    # what the figure draws: a per-pair cap, because the benchmark is not balanced and at 5,000 per pair
    # m6A alone is 48 % of the cloud. The LAYOUT above used every site; only the drawing is capped.
    keep = (d.assign(_i=np.arange(len(d)))
             .groupby("ds", group_keys=False)
             .apply(lambda g: g.sample(min(len(g), DRAW_CAP), random_state=seed))._i.values)
    drawn = np.zeros(len(d), bool)
    drawn[keep] = True
    print(f"the figure draws {drawn.sum():,} of them ({DRAW_CAP} per pair at most)")

    sp = d.ds.map(common.datasets().set_index("ds").assembly)
    pd.DataFrame(dict(row=d.row, ds=d.ds, modification=d["mod"], chemical_class=cls,
                      assembly=sp, clade=sp.map(style.CLADE), x=Y[:, 0], y=Y[:, 1], draw=drawn)).assign(
        neighbours=K, nb_class=nb_cls, nb_macro=nb_macro, nb_macro_null=float(null.mean()),
        nb_macro_p=macro_p, nb_modification=nb_mod, nb_chance=chance,
        seed=seed).to_csv(os.path.join(ROOT, out), index=False)
    print(f"wrote {out}")

    # ---- the species table, for supplementary S20 -----------------------------------------------------
    # One centroid per (species, modification), then the cosine between two species that share a
    # modification, beside their divergence. Comparing species WITHIN a modification is what makes this
    # readable: across modifications a species' centroid moves mostly by which modifications it carries.
    _, lut = common.divergence()
    g = pd.DataFrame(dict(sp=sp.values, mod=d["mod"].values))
    cent = {}
    for (a, m), ix in g.groupby(["sp", "mod"]).groups.items():
        if len(ix) >= MIN_SITES:
            v = Z[np.asarray(ix)].mean(0)
            cent[(a, m)] = v / np.linalg.norm(v)
    rows = []
    for m in sorted({k[1] for k in cent}):
        sps = sorted(k[0] for k in cent if k[1] == m)
        for i, a in enumerate(sps):
            for b in sps[i + 1:]:
                rows.append(dict(modification=m, a=a, b=b, n_a=int((g.sp.eq(a) & g["mod"].eq(m)).sum()),
                                 n_b=int((g.sp.eq(b) & g["mod"].eq(m)).sum()),
                                 cosine=float(cent[(a, m)] @ cent[(b, m)]),
                                 mya=lut.get(frozenset((a, b)), np.nan)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ROOT, SPP), index=False)
    dated = t.dropna(subset=["mya"])
    from scipy.stats import spearmanr
    r = spearmanr(dated.mya, dated.cosine)
    print(f"wrote {SPP}: {len(t)} species pairs over {t.modification.nunique()} modifications, "
          f"{len(dated)} with a TimeTree age")
    print(f"  pooled Spearman(cosine, divergence) = {r.statistic:+.3f}  P = {r.pvalue:.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.exit(main(a.n, a.seed, a.src, a.out))
