"""Every number figure 7 draws, in three tables, from the zero-shot validation outputs.

    mammals.csv  9 species of the nanopore m6A atlas (Zhang 2026), sites >= 100 nt from exon junctions and
                 transcript ends: 5-mer-stratified AUROC of HiRM-S and HiRM-ST, zero-shot (glob+mod) with a
                 bootstrap CI, the species' own head where it has an m6A pair, and the composition baseline
    fungi.csv    2 fungi of the A-to-I study (Teichert 2017), same columns
    heads.csv    the fungal sites scored through each inosine head of both models

The composition baseline is the same everywhere: a logistic regression on base fractions (A/C/G/U at +-10/25/50/
100 nt) TRAINED ON THE TEST SPECIES' OWN LABELS, out-of-fold over 5 folds -- it has seen labels the model has not.

usage: python -I scripts/fig7_data.py <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zeroshot_bacteria_psi import strat_auc       # noqa: E402

MAM = Path("runs_h/variants/zeroshot_mammals")
FUN = Path("runs_h/variants/zeroshot_fungal_editing")
NBOOT, SEED = 300, 0


def boot(g, col, rng, key):
    P, N = g[g.label == 1], g[g.label == 0]
    bs = [strat_auc(pd.concat([P.iloc[rng.integers(0, len(P), len(P))], N.iloc[rng.integers(0, len(N), len(N))]]),
                    col, key) for _ in range(NBOOT)]
    return np.percentile(bs, [2.5, 97.5])


def comp_lr(seqs, labels, key_series, centre):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = []
    for h in (10, 25, 50, 100):
        sub = seqs.str[centre - h:centre + h + 1]
        for b in "ACGU":
            X.append((sub.str.count(b) / (2 * h + 1)).values)
    X = np.stack(X, 1)
    y = labels.values
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        oof[te] = m.decision_function(X[te])
    return oof


def mammals(rng):
    d = pd.read_parquet(MAM / "sites_junctions.parquet", columns=["id", "species", "seen", "label", "dist_jx", "dist_end"])
    w = pd.read_parquet(MAM / "genomic_windows.parquet", columns=["id", "kmer_genomic"]).set_index("id").kmer_genomic
    d = d[d.id.isin(w.index)].dropna(subset=["dist_jx"])
    d = d[(d.dist_jx >= 100) & (d.dist_end >= 100)].copy()
    d["kmer"] = d.id.map(w)
    for c, f in [("S", "zsg_to_score_scored_globmod.parquet"), ("ST", "zsg_to_score_scored_globmod_annot.parquet"),
                 ("S_own", "owng_to_score_scored.parquet"), ("ST_own", "owng_to_score_scored_annot.parquet")]:
        d[c] = d.id.map(pd.read_parquet(MAM / f).set_index("id").logit)
    base = pd.read_csv(MAM / "genomic_trained_baseline.csv")
    base = base[base.stratum == "far"].set_index("species").lr_comp
    rows = []
    for sp, g in d.groupby("species"):
        r = dict(species=sp, seen=bool(g.seen.iloc[0]), positives=int(g.label.sum()), negatives=int((g.label == 0).sum()))
        for c in ("S", "ST"):
            r[c] = strat_auc(g, c, "kmer")
            r[c + "_lo"], r[c + "_hi"] = boot(g, c, rng, "kmer")
        for c in ("S_own", "ST_own"):
            r[c] = strat_auc(g, c, "kmer") if g[c].notna().all() else np.nan
        r["composition"] = base[sp]
        rows.append(r)
        print(sp, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    return pd.DataFrame(rows)


def fungi(rng):
    d = pd.read_parquet(FUN / "sites.parquet")
    d["seq"] = d.id.map(pd.read_parquet(FUN / "to_score.parquet").set_index("id").seq)
    for c, f in [("S", "to_score_scored_globmod.parquet"), ("ST", "st_to_score_scored_globmod_annot.parquet"),
                 ("S_own", "to_score_scored.parquet"), ("ST_own", "st_to_score_scored_annot.parquet")]:
        d[c] = d.id.map(pd.read_parquet(FUN / f).set_index("id").logit)
    rows = []
    for sp, g in d.groupby("species"):
        g = g.copy()
        g["comp"] = comp_lr(g.seq, g.label, g.k5, 100)
        r = dict(species=sp, seen=False, positives=int(g.label.sum()), negatives=int((g.label == 0).sum()))
        for c in ("S", "ST"):
            r[c] = strat_auc(g, c, "k5")
            r[c + "_lo"], r[c + "_hi"] = boot(g, c, rng, "k5")
        r["S_own"], r["ST_own"] = strat_auc(g, "S_own", "k5"), strat_auc(g, "ST_own", "k5")   # N. crassa head
        r["composition"] = strat_auc(g, "comp", "k5")
        rows.append(r)
        print(sp, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    return pd.DataFrame(rows)


def heads():
    d = pd.read_parquet(FUN / "sites.parquet")
    rows = []
    for model, f in [("HiRM-S", None), ("HiRM-ST", "st_heads_scored_annot.parquet")]:
        if f is None:
            continue
        s = pd.read_parquet(FUN / f)
        s[["sid", "head"]] = s.id.str.split("|", expand=True)
        for h, g in s.groupby("head"):
            x = d.assign(v=d.id.map(g.set_index("sid").logit))
            for sp, y in x.groupby("species"):
                rows.append(dict(model=model, head=h, species=sp, auroc=strat_auc(y, "v", "k5")))
    # HiRM-S per head was written by zeroshot_fungal_editing.py with display names; map them back to pair ids
    name = {"N. crassa  (fungal)": "NC12__I", "F. graminearum (fungal)": "ASM24013v3__I",
            "F. verticillioides (fungal)": "ASM14955v1__I", "human  (ADAR)": "hg38__I", "mouse  (ADAR)": "mm10__I",
            "fly    (ADAR)": "BDGP6__I"}
    t = pd.read_csv(FUN / "heads_comparison.csv", index_col=0)
    for disp, h in name.items():
        for sp in t.columns:
            rows.append(dict(model="HiRM-S", head=h, species=sp, auroc=float(t.loc[disp, sp])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    heads().to_csv(out / "heads.csv", index=False)
    fungi(rng).to_csv(out / "fungi.csv", index=False)
    mammals(rng).to_csv(out / "mammals.csv", index=False)
    print("wrote", out)
