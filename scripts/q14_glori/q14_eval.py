"""Q14 scoring inputs and metrics.

  inputs   chunked score_seqs parquets (id, dataset=hg38__m6A, 1001-nt seq) for each model dir under score/, and
           HiRM-ST's 41 annotation features for every candidate, computed by the training code itself
           (zeroshot_annot.fake_prep + annot_features.build on the hg38 RefSeq cache prep_h/annot/cache/hg38.npz).
  metrics  merges the logits and writes metrics.csv / paired.csv / per_gene.csv.

Evaluation sets: `main` = exact-position exclusion AND no m6A train/validation row within 8 mismatches (any
species); `exact_only` = exact-position exclusion only (sensitivity). Subsets: all A; DRACH A only.
Metrics (per model, with 95% CIs from a bootstrap over GENES, B resamples, the same resamples for every model):
  auroc, auprc (at the set's own prevalence), auroc_within_5mer (AUROC inside each centre 5-mer, averaged with
  weights = positives of that 5-mer; 5-mers lacking either class are skipped), and two per-gene ranking metrics
  over genes with >= 1 positive and >= 5 candidates: r_precision (top-k candidates of the gene, k = its number of
  positives; share that are positives) and p_at_1 (the gene's top-scored A is a positive). Ties at the cut are
  broken at random with a fixed seed.
Reference scores: `drach` (1 if the centre 5-mer is DRACH) and `kmer5_prior` (positive rate of the centre 5-mer
among HiRM's own hg38 m6A train/validation rows -- training data only, nothing from GLORI).

usage: python -I q14_eval.py inputs | metrics
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("/CBBL/home/duongtt/rm_project/panrm")
W = Path(os.environ.get("Q14_W", P / "runs_h/q14_glori"))  # Q14_W: test dirs only
S = W / "score"
MODELS = {"hirms": "HiRM-S", "hirmst": "HiRM-ST", "spec": "YModPred (human m6A only)"}
CHUNK = 1_000_000
B = 500
MIN_CAND = 5


def inputs():
    sys.path.insert(0, str(P / "scripts"))
    import zeroshot_annot as Z
    import annot_features as AF
    c = pd.read_parquet(W / "candidates.parquet")
    X = np.load(W / "windows.npy", mmap_mode="r")
    for m in MODELS:
        (S / m).mkdir(parents=True, exist_ok=True)
    # annotation features (CPU), in candidate order
    work = W / "annot"
    (work / "out" / "cache").mkdir(parents=True, exist_ok=True)
    link = work / "out" / "cache" / "hg38.npz"
    if not link.exists():
        link.symlink_to(P / "prep_h/annot/cache/hg38.npz")
    Z.fake_prep(work / "prep", "hg38", c.Chrom.astype(str).values, c.pos.values, c.strand.astype(str).values,
                np.asarray(X))
    AF.build("hg38", work / "prep", work / "out")
    f = np.load(work / "out" / "rows" / "hg38.npz")
    feats = np.empty((len(c), AF.F), np.float32)
    feats[f["row"]] = f["feat"]
    lut = np.array(list("ACGTN"))
    for k, a in enumerate(range(0, len(c), CHUNK)):
        b = min(a + CHUNK, len(c))
        name = f"chunk_{k:02d}.parquet"
        seqs = ["".join(r) for r in lut[np.asarray(X[a:b])]]
        pd.DataFrame(dict(id=c.id.values[a:b], dataset="hg38__m6A", seq=seqs)).to_parquet(S / name, index=False)
        np.save(S / f"feats_{k:02d}.npy", feats[a:b])
        for m in MODELS:
            l = S / m / name
            if not l.exists():
                l.symlink_to(S / name)
        print(f"{name}: rows {a:,}-{b:,}", flush=True)
    # scoring control: 2,000 stored hg38__m6A TEST rows through the same score_seqs path; metrics() compares the
    # result with each run's own saved test predictions (pred_hg38__m6A.parquet)
    meta = pd.read_parquet(P / "prep_h/meta.parquet", columns=["row", "ds", "part"], filters=[("ds", "==", "hg38__m6A")])
    rows = np.sort(meta[meta.part == -1].row.sample(2000, random_state=0).values)
    Xp = np.load(P / "prep_h/seq_1001.npy", mmap_mode="r")
    seqs = ["".join(r) for r in lut[np.asarray(Xp[rows])]]
    (S / "control").mkdir(exist_ok=True)
    pd.DataFrame(dict(id=rows, dataset="hg38__m6A", seq=seqs)).to_parquet(S / "control" / "control.parquet", index=False)
    np.save(S / "control" / "feats.npy", np.asarray(np.load(P / "prep_h/annot/feats.npy", mmap_mode="r")[rows]))
    for m in MODELS:
        (S / f"control_{m}").mkdir(exist_ok=True)
        l = S / f"control_{m}" / "control.parquet"
        if not l.exists():
            l.symlink_to(S / "control" / "control.parquet")


RUN_DIR = {"hirms": P / "runs_h/P/final/hirm2_all_pair_final_f2_s0",
           "hirmst": P / "runs_h/P/annot/hirm2_all_pair_annot_f2_s0",
           "spec": P / "runs_h/q14_glori/specialist/ymodpred_all_pair_q14_f2_s0"}


def control():
    out = {}
    for m, d in RUN_DIR.items():
        f = next(iter(sorted((S / f"control_{m}").glob("control_scored*.parquet"))), None)
        if f is None:
            out[m] = "not scored"
            continue
        s = pd.read_parquet(f).set_index("id").logit
        ref = pd.read_parquet(d / "pred_hg38__m6A.parquet").set_index("row").prob
        p = 1 / (1 + np.exp(-s.astype(np.float64)))
        j = ref.reindex(p.index)
        out[m] = dict(n=int(j.notna().sum()), max_abs_diff=round(float((p - j).abs().max()), 5),
                      pearson=round(float(np.corrcoef(p[j.notna()], j.dropna())[0, 1]), 6))
    return out


# ---- metrics on grouped weights (exact tie handling, O(n) per resample after one sort) --------------------------

class Ranker:
    def __init__(self, score, y):
        u, inv = np.unique(-score, return_inverse=True)        # groups in descending score order
        self.inv, self.ng, self.y = inv, len(u), y.astype(bool)

    def auroc_ap(self, w):
        gp = np.bincount(self.inv, weights=w * self.y, minlength=self.ng)
        gn = np.bincount(self.inv, weights=w * ~self.y, minlength=self.ng)
        P_, N_ = gp.sum(), gn.sum()
        cp = np.cumsum(gp)
        auroc = float(((cp - gp + 0.5 * gp) * gn).sum() / (P_ * N_))
        tp, fp = cp, np.cumsum(gn)
        prec = tp / np.maximum(tp + fp, 1e-12)
        ap = float((gp / P_ * prec).sum())                     # sklearn's step definition
        return auroc, ap


class KmerRanker:
    """AUROC inside each 5-mer, averaged with the 5-mer's positive weight as weight"""
    def __init__(self, score, y, kmer):
        kc, kinv = np.unique(kmer, return_inverse=True)
        o = np.lexsort((-score, kinv))
        key = np.stack([kinv[o], -score[o]], 1)
        brk = np.r_[True, (np.diff(key, axis=0) != 0).any(1)]
        g = np.cumsum(brk) - 1
        self.ginv = np.empty(len(o), np.int64)
        self.ginv[o] = g
        self.gk = kinv[o][brk]                                 # kmer of each group, groups sorted by kmer then score
        self.ng, self.nk, self.y = int(g[-1]) + 1, len(kc), y.astype(bool)

    def value(self, w):
        gp = np.bincount(self.ginv, weights=w * self.y, minlength=self.ng)
        gn = np.bincount(self.ginv, weights=w * ~self.y, minlength=self.ng)
        cp = np.cumsum(gp)
        kp = np.bincount(self.gk, weights=gp, minlength=self.nk)
        kn = np.bincount(self.gk, weights=gn, minlength=self.nk)
        start = np.r_[0, np.cumsum(kp)][:-1][self.gk]          # positive weight of earlier groups of other kmers
        num = np.bincount(self.gk, weights=(cp - start - 0.5 * gp) * gn, minlength=self.nk)
        ok = (kp > 0) & (kn > 0)
        a = num[ok] / (kp[ok] * kn[ok])
        return float(np.average(a, weights=kp[ok]))


def per_gene(score, y, gene, rng):
    d = pd.DataFrame(dict(s=score + rng.random(len(score)) * 1e-9 * (np.abs(score).max() + 1), y=y, g=gene))
    d = d.sort_values(["g", "s"], ascending=[True, False])
    d["r"] = d.groupby("g").cumcount()
    k = d.groupby("g").y.transform("sum")
    n = d.groupby("g").y.transform("size")
    d = d[(k > 0) & (n >= MIN_CAND)]
    k = d.groupby("g").y.transform("sum")
    top = d[d.r < k]
    rp = top.groupby("g").y.mean()
    p1 = d[d.r == 0].set_index("g").y.astype(float)
    return pd.DataFrame(dict(r_precision=rp, p_at_1=p1))


def kmer5_prior():
    meta = pd.read_parquet(P / "prep_h/meta.parquet", columns=["row", "ds", "label", "part"],
                           filters=[("ds", "==", "hg38__m6A")])
    m = meta[meta.part != -1].sort_values("row")
    X = np.load(P / "prep_h/seq_1001.npy", mmap_mode="r")
    k = np.empty((len(m), 5), np.int8)
    rows = m.row.values
    for i in range(0, len(rows), 1 << 20):
        k[i:i + (1 << 20)] = X[rows[i:i + (1 << 20)], 498:503]
    km = ["".join("ACGTN"[j] for j in r) for r in k]
    return pd.DataFrame(dict(kmer5=km, y=m.label.values)).groupby("kmer5").y.mean()


def metrics():
    c = pd.read_parquet(W / "candidates.parquet")
    for m in MODELS:
        parts = [pd.read_parquet(f, columns=["id", "logit"]) for f in sorted((S / m).glob("chunk_*_scored*.parquet"))]
        s = pd.concat(parts).set_index("id").logit
        if len(s) != len(c) or s.index.duplicated().any():
            raise SystemExit(f"{m}: {len(s):,} scores for {len(c):,} candidates")
        c[m] = c.id.map(s).astype(np.float64)
    prior = kmer5_prior()
    c["kmer5_prior"] = c.kmer5.map(prior).fillna(prior.mean()).astype(np.float64)
    c["drach_score"] = c.drach.astype(np.float64)
    scorers = list(MODELS) + ["kmer5_prior", "drach_score"]
    near = (c.mm_hg38 <= 8) | (c.mm_other <= 8)
    sets = {"main": c[~near], "exact_only": c}
    rows, paired, gene_rows = [], [], []
    for sname, d0 in sets.items():
        for sub in ("all_A", "DRACH"):
            d = d0[d0.drach] if sub == "DRACH" else d0
            d = d.reset_index(drop=True)
            y = d.label.values
            gcode, guniq = pd.factorize(d.gene)
            rng = np.random.default_rng(0)
            boot = [np.bincount(rng.integers(0, len(guniq), len(guniq)), minlength=len(guniq)) for _ in range(B)]
            res = {}
            for sc in scorers:
                v = d[sc].values
                R = Ranker(v, y)
                K = KmerRanker(v, y, d.kmer5.values)
                pg = per_gene(v, y, d.gene.values, np.random.default_rng(1))
                gidx = pd.Index(guniq)
                pg_i = gidx.get_indexer(pg.index)
                one = np.ones(len(d))
                pt = dict(zip(("auroc", "auprc"), R.auroc_ap(one)))
                pt["auroc_within_5mer"] = K.value(one)
                pt["r_precision"], pt["p_at_1"] = pg.r_precision.mean(), pg.p_at_1.mean()
                bs = {k: [] for k in pt}
                for cnt in boot:
                    w = cnt[gcode].astype(np.float64)
                    a, ap = R.auroc_ap(w)
                    bs["auroc"].append(a); bs["auprc"].append(ap)
                    bs["auroc_within_5mer"].append(K.value(w))
                    gw = cnt[pg_i].astype(np.float64)
                    ok = gw.sum() > 0                    # a resample can miss every ranked gene in a tiny subset
                    bs["r_precision"].append(np.average(pg.r_precision.values, weights=gw) if ok else np.nan)
                    bs["p_at_1"].append(np.average(pg.p_at_1.values, weights=gw) if ok else np.nan)
                res[sc] = {k: np.array(v_) for k, v_ in bs.items()}
                for k in pt:
                    lo, hi = np.nanpercentile(res[sc][k], [2.5, 97.5])
                    rows.append(dict(set=sname, subset=sub, model=MODELS.get(sc, sc), metric=k, value=round(float(pt[k]), 4),
                                     ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4), positives=int(y.sum()),
                                     negatives=int(len(y) - y.sum()), genes=len(guniq), genes_ranked=len(pg)))
                if sname == "main" and sub == "all_A" and sc in MODELS:
                    gene_rows.append(pg.assign(model=MODELS[sc]).reset_index().rename(columns={"index": "gene", "g": "gene"}))
                res[sc]["point"] = pt
            for a_, b_ in (("hirms", "spec"), ("hirmst", "spec"), ("hirmst", "hirms")):
                for k in res[a_]["point"]:
                    dlt = res[a_][k] - res[b_][k]
                    paired.append(dict(set=sname, subset=sub, comparison=f"{MODELS[a_]} - {MODELS[b_]}", metric=k,
                                       delta=round(float(res[a_]["point"][k] - res[b_]["point"][k]), 4),
                                       ci_lo=round(float(np.nanpercentile(dlt, 2.5)), 4),
                                       ci_hi=round(float(np.nanpercentile(dlt, 97.5)), 4),
                                       share_boot_gt0=round(float(np.nanmean(dlt > 0)), 3)))
            print(f"{sname}/{sub}: {int(y.sum()):,} pos, {int(len(y) - y.sum()):,} neg, {len(guniq):,} genes", flush=True)
    pd.DataFrame(rows).to_csv(W / "metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(W / "paired.csv", index=False)
    pd.concat(gene_rows).to_csv(W / "per_gene_main.csv", index=False)
    c[["id", "Chrom", "chr", "pos", "strand", "gene", "label", "AG", "A", "ratio", "kmer5", "drach", "mm_hg38",
       "mm_other"] + scorers].to_parquet(W / "scored_candidates.parquet", index=False)
    ctl = control()
    json.dump(ctl, open(W / "scoring_control.json", "w"), indent=1)
    print("scoring control:", json.dumps(ctl))
    print(pd.DataFrame(rows).query("metric in ['auroc','auprc','auroc_within_5mer','r_precision']").to_string())


if __name__ == "__main__":
    {"inputs": inputs, "metrics": metrics}[sys.argv[1]]()
