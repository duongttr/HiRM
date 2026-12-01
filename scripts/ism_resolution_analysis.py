"""Professor question 15: is the DRACH logo HiRM-S learned for m6A still there on positives whose position comes from
a single-nucleotide assay, and on those of them that do not carry DRACH?

Reads the npz written by
    panrm_train.py --out runs_h/P/final ... --no_dedup --ism runs_h/P/ism_resolution --ism_groups groups.parquet
(one sweep per pair x group, same rule as the published logo: the first 400 called test positives, +-25 nt, effect =
logit(original) - mean logit(three mutants)), and writes to manuscript/attachments/Q15_m6A_by_resolution/:

  ism_logos_by_resolution.png/.pdf      logos, +-5 nt, human and mouse x (all, single-nt, peak-only, single-nt w/o DRACH)
  ism_sites_spread.csv                  how many chromosomes / 1-Mb bins the scored sites come from
  ism_drach_effects_by_resolution.csv   mean ISM effect of each base at -2..+2 with 95% site-bootstrap CI and the
                                        number of scored sites that carry the base there
  ism_profile_by_resolution.csv         per-position importance (mean effect of the base present, mean |effect|), +-25
  ism_logo_similarity.csv               Pearson r between logo matrices (+-5 and +-25 nt, centre excluded), with a
                                        split-half reference for each group

usage: python -I scripts/ism_resolution_analysis.py [random|testorder ...]   (default: both)

Each output below exists twice, suffixed _random (400 random called positives per group, seed 0: the main result)
and _testorder (the published rule, whose sites all lie in the first ~1.3 Mb of chr1 for human).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figs"))
import common  # noqa: E402

SETS = {"random": ROOT / "runs_h/P/ism_resolution/random_seed0",   # 400 random called positives per group
        "testorder": ROOT / "runs_h/P/ism_resolution"}             # the published rule: first 400 in test order
OUT = ROOT / "manuscript/attachments/Q15_m6A_by_resolution"
BASES = "ACGU"
GROUPS = [("all", "all positives"), ("snt", "single-nucleotide assay"), ("peak", "peak only (position from motif)"),
          ("snt_drach", "single-nucleotide, DRACH"), ("snt_nodrach", "single-nucleotide, not DRACH")]
SPECIES = [("hg38__m6A", "human"), ("mm10__m6A", "mouse")]
SPAN = 5
RNG = np.random.default_rng(0)
NBOOT = 2000


def load(IN, ds, g):
    z = np.load(IN / f"ism_fine_{ds}__{g}.npz", allow_pickle=True)
    return dict(effect=z["effect"], onehot=z["onehot"], centre=int(z["centre"]), n=int(z["n"]),
                rows=z["rows"] if "rows" in z.files else None)


def pwm(rec, idx=None):
    if idx is not None:
        rec = dict(rec, effect=rec["effect"][idx], onehot=rec["onehot"][idx])
    return common.ism_pwm(rec)


def flat(m, c, span):
    sl = [p for p in range(c - span, c + span + 1) if p != c]
    return m[sl].ravel()


def main(sel):
    IN = SETS[sel]
    OUT.mkdir(parents=True, exist_ok=True)
    R = {(ds, g): load(IN, ds, g) for ds, _ in SPECIES for g, _ in GROUPS if (IN / f"ism_fine_{ds}__{g}.npz").exists()}
    # 0) under the published rule the "all" group must reproduce the published logo (runs_h/P/ism)
    chk = []
    for ds, sp in (SPECIES if sel == "testorder" else []):
        pub = common.ism()[ds]
        new = R[(ds, "all")]
        same_n = pub["effect"].shape == new["effect"].shape
        maxdiff = float(np.abs(pub["effect"] - new["effect"]).max()) if same_n else np.nan
        chk.append(dict(dataset=ds, published_n=pub["n"], recomputed_n=new["n"], max_abs_effect_diff=maxdiff,
                        onehot_identical=bool(same_n and (pub["onehot"] == new["onehot"]).all())))
    if chk:
        pd.DataFrame(chk).to_csv(OUT / "ism_reproduces_published.csv", index=False)
        print(pd.DataFrame(chk).to_string(index=False))

    # 1) DRACH positions: mean effect of each base, site bootstrap
    rows = []
    for (ds, g), r in R.items():
        c, n = r["centre"], r["n"]
        m = pwm(r)
        boots = np.stack([pwm(r, RNG.integers(0, n, n)) for _ in range(NBOOT)])
        carry = r["onehot"].sum(0)
        for off in (-2, -1, 1, 2):
            for b, base in enumerate(BASES):
                lo, hi = np.percentile(boots[:, c + off, b], [2.5, 97.5])
                rows.append(dict(selection=sel, dataset=ds, group=g, n_sites=n, offset=off, base=base,
                                 mean_effect=round(float(m[c + off, b]), 4), ci_low=round(float(lo), 4),
                                 ci_high=round(float(hi), 4), sites_carrying=int(carry[c + off, b])))
    E = pd.DataFrame(rows)
    E.to_csv(OUT / f"ism_drach_effects_by_resolution_{sel}.csv", index=False)

    # 2) per-position importance
    prof = []
    for (ds, g), r in R.items():
        c = r["centre"]
        for p in range(r["effect"].shape[1]):
            e = r["effect"][:, p]
            prof.append(dict(selection=sel, dataset=ds, group=g, offset=p - c, mean_effect=round(float(e.mean()), 4),
                             mean_abs_effect=round(float(np.abs(e).mean()), 4)))
    P = pd.DataFrame(prof)
    P.to_csv(OUT / f"ism_profile_by_resolution_{sel}.csv", index=False)

    # 3) similarity between logos, with a split-half reference
    sim = []
    for ds, sp in SPECIES:
        for a, b in [("snt", "peak"), ("snt", "all"), ("peak", "all"), ("snt_nodrach", "snt_drach"),
                     ("snt_nodrach", "peak"), ("snt_nodrach", "all")]:
            if (ds, a) not in R or (ds, b) not in R:
                continue
            ra, rb = R[(ds, a)], R[(ds, b)]
            c = ra["centre"]
            for span in (SPAN, 25):
                sim.append(dict(dataset=ds, a=a, b=b, span=span,
                                pearson_r=round(float(np.corrcoef(flat(pwm(ra), c, span), flat(pwm(rb), c, span))[0, 1]), 3)))
        for g, _ in GROUPS:
            if (ds, g) not in R:
                continue
            r = R[(ds, g)]
            c, n = r["centre"], r["n"]
            for span in (SPAN, 25):
                rs = []
                for _ in range(200):
                    perm = RNG.permutation(n)
                    h1, h2 = perm[: n // 2], perm[n // 2:]
                    rs.append(np.corrcoef(flat(pwm(r, h1), c, span), flat(pwm(r, h2), c, span))[0, 1])
                sim.append(dict(dataset=ds, a=g, b=f"{g} (split half, mean of 200)", span=span,
                                pearson_r=round(float(np.mean(rs)), 3)))
    for g, _ in GROUPS:
        if ("hg38__m6A", g) in R and ("mm10__m6A", g) in R:
            ra, rb = R[("hg38__m6A", g)], R[("mm10__m6A", g)]
            c = ra["centre"]
            for span in (SPAN, 25):
                sim.append(dict(dataset="hg38 vs mm10", a=g, b=g, span=span,
                                pearson_r=round(float(np.corrcoef(flat(pwm(ra), c, span), flat(pwm(rb), c, span))[0, 1]), 3)))
    S = pd.DataFrame(sim).assign(selection=sel)
    S.to_csv(OUT / f"ism_logo_similarity_{sel}.csv", index=False)
    print(S.to_string(index=False))

    # 3b) where the scored sites are: the published rule takes the first rows of the test set
    meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "Chrom", "Pos"]).set_index("row")
    spread = []
    for (ds, g), r in R.items():
        x = meta.loc[r["rows"]]
        spread.append(dict(selection=sel, dataset=ds, group=g, n_sites=r["n"], n_chromosomes=x.Chrom.nunique(),
                           top_chromosome_share=round(float(x.Chrom.value_counts(normalize=True).iloc[0]), 3),
                           n_1Mb_bins=int((x.Chrom.astype(str) + ":" + (x.Pos // 1_000_000).astype(str)).nunique())))
    pd.DataFrame(spread).to_csv(OUT / f"ism_sites_spread_{sel}.csv", index=False)
    print(pd.DataFrame(spread).to_string(index=False))

    # 4) logos
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import logomaker
    import style
    show = ["all", "snt", "peak", "snt_nodrach"]
    title = dict(GROUPS)
    fig, axes = plt.subplots(len(SPECIES), len(show), figsize=(7.2, 2.9), squeeze=False)
    ylim = max(np.abs(pwm(R[(ds, g)])).max() for ds, _ in SPECIES for g in show)
    for i, (ds, sp) in enumerate(SPECIES):
        for k, g in enumerate(show):
            ax = axes[i, k]
            r = R[(ds, g)]
            c = r["centre"]
            m = pwm(r)[c - SPAN:c + SPAN + 1]
            df = pd.DataFrame(m, columns=list(BASES), index=np.arange(-SPAN, SPAN + 1))
            logomaker.Logo(df, ax=ax, color_scheme={"A": "#2e7d5b", "C": "#2b6ca3", "G": "#c58a2e", "U": "#a8423f"},
                           show_spines=False, flip_below=True)
            ax.set_ylim(-ylim * 1.05, ylim * 1.05)
            ax.axhline(0, color=style.FAINT, lw=0.5, zorder=0)
            ax.set_xticks(range(-SPAN, SPAN + 1))
            ax.set_xticklabels([str(v) if v else "" for v in range(-SPAN, SPAN + 1)], fontsize=6)
            ax.tick_params(length=0, labelsize=6)
            if k == 0:
                ax.set_ylabel(f"{sp}\nISM effect (logit)", fontsize=7)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(f"{title[g]}", fontsize=7)
            ax.text(0.98, 0.04, f"n = {r['n']}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                    color=style.SOFT)
            if i == len(SPECIES) - 1:
                ax.set_xlabel("position relative to the modified A", fontsize=6.5)
    how = ("400 random called test positives per group" if sel == "random"
           else "first 400 called test positives in test order, the rule of Fig. 5b")
    fig.suptitle(f"HiRM-S mutagenesis logo for m6A by evidence resolution ({how})", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"ism_logos_by_resolution_{sel}.{ext}", dpi=300)
    print("wrote", OUT)


if __name__ == "__main__":
    for sel in (sys.argv[1:] or SETS):
        main(sel)
