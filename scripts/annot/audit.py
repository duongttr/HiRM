"""Part G of RNA_MOD_MODEL_DESIGN_SPEC.md, answered with measurements on this dataset rather than with opinion.

Four questions, four sub-commands:

  validate  Is `Pos` 0-based? The negative sampler recorded the region class it drew each negative from. This
            recomputes that class from the GFF at Pos+0 and at Pos+1 and reports which convention reproduces
            the sampler's own answer. It validates the coordinate convention and the region-class code at once.
  regions   How different are the region classes of the positives and of the negatives, pair by pair? The
            sampler matched the class only for its `global` slot and for the global fallback of the other two,
            so whatever is left over is what an annotation feature could separate the classes by for a reason
            that is not biology.
  probe     The annotation-only baseline the spec marks [BAT BUOC] (E.1): logistic regression on the 41
            features alone, per pair, trained on the training folds and scored on the test part. A high AUPRC
            here does not mean the features are good; it means the two classes differ in annotation, and the
            number is the ceiling on how much of a gain could be an artefact of how negatives were drawn.
  meta      Assay technology and sample attribution per pair, from the databases' own metadata. Decides C.8
            (the enzyme/context vector) and says which technologies could be held out (A.6 Test A).

usage: python audit.py {validate|regions|probe|meta} [--out DIR]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from annot_features import NAMES, IDX, COLS, build as build_features   # noqa: E402

PREP = Path("/CBBL/home/duongtt/rm_project/panrm/prep_h")
ANNOT = PREP / "annot"
MERGE = {"A-I": "I"}


def meta_table(cols=("row", "ds", "Assembly", "modType", "label", "Chrom", "Pos", "Strand", "part")):
    m = pq.read_table(PREP / "meta.parquet", columns=list(cols)).to_pandas()
    # keep the wide text columns dictionary-encoded: 18.8 M Python strings per column is several GB and the
    # probe was OOM-killed building them
    for c in ("Assembly", "Chrom", "Strand", "modType", "ds"):
        if c in m and m[c].dtype != "category":
            m[c] = m[c].astype("category")
    return m


def load_features():
    """the merged store, memory-mapped.

    This shell's cgroup allows 8 GB in total, and the array is 3.1 GB: stitching the per-assembly files into
    RAM here (the first version) plus a pair's own copy was enough to get the probe OOM-killed. merge.py has
    already written feats.npy in meta row order, so map it and let the kernel page it in.
    """
    feat = np.load(ANNOT / "feats.npy", mmap_mode="r")
    seen = feat[:, IDX["annot_none"]] < 0.5 if False else np.ones(len(feat), bool)
    return feat, seen


# ------------------------------------------------------------------------------------------------- validate ----
def region_class(assembly, chrom, pos, strand, offset):
    """region class of each site under `Pos + offset`, by the sampler's precedence order"""
    from annot_features import covering_counts, SENSE_CLASSES, CLS_ORDER
    cache = np.load(ANNOT / "cache" / f"{assembly}.npz", allow_pickle=False)
    lut = {c: i for i, c in enumerate(cache["chroms"].tolist())}
    cid = np.array([lut.get(c, -1) for c in chrom], np.int32)
    st = (strand == "+").astype(np.int8)
    p = pos.astype(np.int64) + offset
    kk = np.where(cid >= 0, cid.astype(np.int64) * 2 + st, -1)
    o = np.argsort(kk, kind="stable")
    o = o[kk[o] >= 0]
    key_rows = {}
    if len(o):
        cuts = np.flatnonzero(np.diff(kk[o])) + 1
        for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(o)]])):
            v = int(kk[o[a]])
            key_rows[(v // 2, v % 2)] = o[a:b]
    other = {(c, 1 - s_): v for (c, s_), v in key_rows.items()}
    args = (cache["cls_key"], cache["cls_off"], cache["cls_s"], cache["cls_e"], p, cid, st)
    cnt = covering_counts(key_rows, *args)
    anti = covering_counts(other, *args)[:, CLS_ORDER["span"]]
    out = np.full(len(p), "intergenic", dtype=object)
    out[cid < 0] = "unknown"
    assigned = cid < 0
    for ci, name in enumerate(SENSE_CLASSES):
        hit = ~assigned & (cnt[:, ci] > 0)
        out[hit] = name
        assigned |= hit
    hit = ~assigned & (anti > 0)
    out[hit] = "antisense"
    return out


def validate(out):
    neg = pq.read_table(ANNOT / "meta" / "negatives.parquet",
                        columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "regionClass",
                                 "negStrategy"]).to_pandas()
    neg["modType"] = neg["modType"].map(lambda s: MERGE.get(s, s))
    m = meta_table()
    rows = []
    for assembly, g in m[m.label == 0].groupby("Assembly", sort=True, observed=True):
        assembly = str(assembly)
        g = g.assign(**{c: g[c].astype(str) for c in ("Chrom", "Strand", "modType")}, Assembly=assembly)
        sub = neg[neg.Assembly == assembly]
        if sub.empty:
            continue
        g = g.sample(n=min(len(g), 40_000), random_state=0)
        j = g.merge(sub, on=["Assembly", "Chrom", "Pos", "Strand", "modType"], how="inner")
        j = j.drop_duplicates(["Chrom", "Pos", "Strand", "modType"])
        if len(j) < 20:
            continue
        rec = dict(assembly=assembly, sampled=len(g), matched=len(j))
        for offset in (0, 1):
            got = region_class(assembly, j.Chrom.values, j.Pos.values, j.Strand.values, offset)
            rec[f"agree_off{offset}"] = round(float((got == j.regionClass.values).mean()), 4)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out / "coord_validation.tsv", sep="\t", index=False)
    print(df.to_string(index=False))
    tot = df.matched.sum()
    for offset in (0, 1):
        w = float((df[f"agree_off{offset}"] * df.matched).sum() / max(tot, 1))
        print(f"offset {offset}: weighted agreement {w:.4f} over {tot:,} matched negatives")
    return df


# -------------------------------------------------------------------------------------------------- regions ----
def regions(out):
    feat, seen = load_features()
    m = meta_table()
    cls = [c for c in NAMES if c.startswith("region_")]
    ci = [IDX[c] for c in cls]
    code = np.empty(len(feat), np.int64)
    for i in range(0, len(feat), 1 << 21):                       # in blocks: the store is memory-mapped
        code[i:i + (1 << 21)] = np.argmax(np.asarray(feat[i:i + (1 << 21), ci[0]:ci[-1] + 1]), axis=1)
    code[~seen] = -1
    m = m.assign(ds=m.ds.astype(str))
    m["region"] = pd.Categorical([cls[c][7:] if c >= 0 else "unseen" for c in code])
    tab = (m.groupby(["ds", "label", "region"], observed=True).size()
           .unstack("region", fill_value=0))
    frac = tab.div(tab.sum(1), axis=0)
    rows = []
    for ds, g in frac.groupby(level=0):
        if len(g) < 2:
            continue
        p = g.xs(1, level="label").iloc[0]
        q = g.xs(0, level="label").iloc[0]
        tv = 0.5 * float(np.abs(p - q).sum())                       # total variation distance of the two
        rows.append(dict(ds=ds, tv_region=round(tv, 4),
                         **{f"pos_{k}": round(v, 4) for k, v in p.items() if v > 0},
                         **{f"neg_{k}": round(v, 4) for k, v in q.items() if v > 0}))
    df = pd.DataFrame(rows).sort_values("tv_region", ascending=False)
    df.to_csv(out / "region_shift.tsv", sep="\t", index=False)
    tab.to_csv(out / "region_counts.tsv", sep="\t")
    print(df[["ds", "tv_region"]].to_string(index=False))
    print(f"\nmedian TV {df.tv_region.median():.3f}  mean {df.tv_region.mean():.3f}  "
          f"pairs with TV > 0.2: {(df.tv_region > 0.2).sum()}/{len(df)}")
    return df


# ---------------------------------------------------------------------------------------------------- probe ----
# sklearn, not a hand-rolled rank: a probe on one-hot features scores whole groups of rows identically, and a
# rank that numbers ties in row order measures the row order. The rows of a pair are positives first, negatives
# after, so the first version of this file read a tie as "every positive below every negative" and reported a
# median AUROC of 0.19 for the region block -- an artefact of argsort, not a finding.
from sklearn.metrics import average_precision_score as _ap, roc_auc_score as _roc   # noqa: E402


def auprc(y, s):
    return float(_ap(y, s)) if 0 < y.sum() < len(y) else float("nan")


def auroc(y, s):
    return float(_roc(y, s)) if 0 < y.sum() < len(y) else float("nan")


def fit_logreg(Xtr, ytr, steps=300, lr=0.5, l2=1e-3):
    """plain gradient descent on standardised features -- no sklearn in this venv, and it is a 41-dim problem"""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    w = np.zeros(Z.shape[1])
    b = float(np.log(max(ytr.mean(), 1e-6) / max(1 - ytr.mean(), 1e-6)))
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = Z.T @ (p - ytr) / len(ytr) + l2 * w
        gb = float((p - ytr).mean())
        w -= lr * g
        b -= lr * gb
    return mu, sd, w, b


def probe(out, groups=None):
    feat, seen = load_features()
    m = meta_table()
    keep = [i for i, (_, g) in enumerate(COLS) if groups is None or g in groups]
    rows = []
    for ds, g in m.groupby("ds", sort=True, observed=True):
        tr = g[(g.part >= 0)]
        if len(tr) > 300_000:                    # a 41-dimensional probe does not need five million rows
            tr = tr.sample(n=300_000, random_state=0)
        te = g[g.part == -1]
        if te.label.nunique() < 2 or tr.label.nunique() < 2:
            continue
        Xtr = np.asarray(feat[np.sort(tr.row.values)])[:, keep].astype(np.float64)
        ytr = tr.label.values[np.argsort(tr.row.values)].astype(np.float64)
        mu, sd, w, b = fit_logreg(Xtr, ytr)
        o = np.argsort(te.row.values)
        Xte = (np.asarray(feat[np.sort(te.row.values)])[:, keep].astype(np.float64) - mu) / sd
        s = Xte @ w + b
        y = te.label.values[o].astype(np.float64)
        rows.append(dict(ds=ds, n_test=len(te), pos=int(y.sum()), base=float(y.mean()),
                         auprc=round(auprc(y, s), 4), auroc=round(auroc(y, s), 4)))
    df = pd.DataFrame(rows)
    df["lift"] = (df.auprc - df.base).round(4)
    df = df.sort_values("auroc", ascending=False)
    name = "probe_annot.tsv" if groups is None else f"probe_{'_'.join(sorted(groups))}.tsv"
    df.to_csv(out / name, sep="\t", index=False)
    print(df.to_string(index=False))
    print(f"\nmedian AUROC {df.auroc.median():.3f}   pairs above 0.6: {(df.auroc > 0.6).sum()}/{len(df)}"
          f"   above 0.7: {(df.auroc > 0.7).sum()}/{len(df)}")
    return df


# ----------------------------------------------------------------------------------------------------- meta ----
def meta_cmd(out):
    """assay technology and sample attribution per pair, streamed (this shell has 8 GB, the merge had not)

    Two questions get answered here and nowhere else:
      * which assay called each positive -- the spec marks leave-one-technology-out [BAT BUOC] (A.6 Test A) and
        reporting split by technology (E.2), and neither is possible without this table;
      * how much of the data is attributable to one sample. The enzyme / context vector of the spec's Part C is
        defined per SAMPLE, and C.8 says to drop the whole part below ~30 % attribution.
    """
    # the 88 pair names, from the homology report rather than from the 18.8 M-row ds column: this shell has 8 GB
    ds_list = sorted(set(pd.read_csv(PREP / "homology_per_dataset.tsv", sep="\t")["ds"]))
    pairs = {tuple(d.split("__", 1)) for d in ds_list}
    pf = pq.ParquetFile(ANNOT / "meta" / "positives.parquet")
    from collections import Counter
    tech = Counter()
    card = Counter()
    n_rows = 0
    for batch in pf.iter_batches(batch_size=100_000,
                                 columns=["Assembly", "modType", "tech", "n_tech", "n_cell", "n_gse", "n_gsm",
                                          "db"]):
        d = batch.to_pydict()
        for i in range(len(d["Pos"] if "Pos" in d else d["Assembly"])):
            a = d["Assembly"][i]
            for lab in {MERGE.get(x, x) for x in str(d["modType"][i]).split(";")}:
                if (a, lab) not in pairs:
                    continue
                n_rows += 1
                ds = f"{a}__{lab}"
                for t in (str(d["tech"][i]).split(";") if d["tech"][i] else []):
                    if t:
                        tech[(ds, t)] += 1
                card[(ds, "n")] += 1
                card[(ds, "db:" + str(d["db"][i]))] += 1
                card[(ds, "one_cell")] += int(d["n_cell"][i] == 1)
                card[(ds, "one_gse")] += int(d["n_gse"][i] == 1)
                card[(ds, "one_gsm")] += int(d["n_gsm"][i] == 1)
                card[(ds, "one_tech")] += int(d["n_tech"][i] == 1)
                card[(ds, "cells")] += int(d["n_cell"][i])
                card[(ds, "gses")] += int(d["n_gse"][i])
    rows = []
    for ds in sorted({k[0] for k in card}):
        n = card[(ds, "n")]
        ts = sorted(((t, c) for (d_, t), c in tech.items() if d_ == ds), key=lambda kv: -kv[1])
        rows.append(dict(ds=ds, sites=n, n_tech=len(ts),
                         one_tech=round(card[(ds, "one_tech")] / max(n, 1), 3),
                         one_cell=round(card[(ds, "one_cell")] / max(n, 1), 3),
                         one_gse=round(card[(ds, "one_gse")] / max(n, 1), 3),
                         one_gsm=round(card[(ds, "one_gsm")] / max(n, 1), 3),
                         mean_cells=round(card[(ds, "cells")] / max(n, 1), 2),
                         mean_gses=round(card[(ds, "gses")] / max(n, 1), 2),
                         top_tech="; ".join(f"{t}:{c}" for t, c in ts[:3])))
    df = pd.DataFrame(rows).sort_values("sites", ascending=False)
    df.to_csv(out / "tech_by_pair.tsv", sep="\t", index=False)
    pd.set_option("display.width", 260, "display.max_colwidth", 60)
    print(df.to_string(index=False))
    tot = df.sites.sum()
    overall = dict(sites=int(tot),
                   one_technology=round(float((df.one_tech * df.sites).sum() / tot), 4),
                   one_cell_line=round(float((df.one_cell * df.sites).sum() / tot), 4),
                   one_GEO_series=round(float((df.one_gse * df.sites).sum() / tot), 4),
                   one_GEO_sample=round(float((df.one_gsm * df.sites).sum() / tot), 4),
                   mean_cell_lines=round(float((df.mean_cells * df.sites).sum() / tot), 2),
                   distinct_technologies=int(len({t for (_, t) in tech})))
    print("\n" + json.dumps(overall, indent=1))
    json.dump(overall, open(out / "meta_overall.json", "w"), indent=1)
    return df


# ------------------------------------------------------------------------------------------------- strategy ----
def rep_tx(assembly, chrom, pos, strand):
    """which representative transcript describes each site (-1 = none), from the cached segmentation"""
    cache = np.load(ANNOT / "cache" / f"{assembly}.npz", allow_pickle=False)
    lut = {c: i for i, c in enumerate(cache["chroms"].tolist())}
    cid = np.array([lut.get(c, -1) for c in chrom], np.int32)
    st = (np.asarray(strand) == "+").astype(np.int8)
    p = np.asarray(pos, np.int64)
    seg_key, seg_start, seg_tx = cache["seg_key"], cache["seg_start"], cache["seg_tx"]
    out = np.full(len(p), -1, np.int64)
    if not len(seg_key):
        return out
    order = np.lexsort((seg_start, seg_key[:, 1], seg_key[:, 0]))
    seg_key, seg_start, seg_tx = seg_key[order], seg_start[order], seg_tx[order]
    k2 = seg_key[:, 0].astype(np.int64) * 2 + seg_key[:, 1]
    bounds = np.flatnonzero(np.diff(k2, prepend=-1))
    spans = {int(k2[b]): (b, bounds[i + 1] if i + 1 < len(bounds) else len(k2))
             for i, b in enumerate(bounds)}
    want = np.where(cid >= 0, cid.astype(np.int64) * 2 + st, -1)
    for key, (a, b) in spans.items():
        r = np.flatnonzero(want == key)
        if not len(r):
            continue
        k = np.searchsorted(seg_start[a:b], p[r], "right") - 1
        ok = k >= 0
        out[r[ok]] = seg_tx[a:b][k[ok]]
    return out


def strategy(out):
    """Is a negative in the same transcript as the positive it stands against? -- spec G.1, measured.

    The strategy name alone does not answer it: `hard:kmer5` draws from the positive's own local pool, but
    `hard:global_region` is the fallback that only matched the coarse region class, and the sampler's log says
    the fallback took 9.3 % of the hard slots overall and 60 % in rice. This recomputes, for every negative of
    the 88 pairs, the representative transcript of the negative and of its matched positive, and reports the
    share that agree. Where that share is low, an annotation feature can separate the classes by naming the
    gene the site is in, which is a property of the draw and not of the biology.
    """
    # One assembly at a time, with the read pushed down into the parquet: all 15.7 M negatives at once needs
    # more than this shell's 8 GB and was OOM-killed.
    m = meta_table()
    m = m[m.label == 0]
    rows = []
    for assembly in sorted({str(a) for a in m.Assembly.unique()}):
        g = m[m.Assembly.astype(str) == assembly]
        g = g.assign(**{c: g[c].astype(str) for c in ("Chrom", "Strand", "modType", "ds")}, Assembly=assembly)
        sub = pq.read_table(ANNOT / "meta" / "negatives.parquet",
                            columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "negStrategy",
                                     "matchedPositive"],
                            filters=[("Assembly", "=", assembly)]).to_pandas()
        if sub.empty:
            continue
        sub["modType"] = sub["modType"].map(lambda s: MERGE.get(s, s))
        j = g.merge(sub, on=["Assembly", "Chrom", "Pos", "Strand", "modType"], how="inner")
        if j.empty:
            continue
        parts = j.matchedPositive.str.split(":", expand=True)
        if parts.shape[1] < 4:
            continue
        pchrom, ppos, pstrand = parts[1].values, parts[2].astype(np.int64).values, parts[3].values
        tn = rep_tx(assembly, j.Chrom.values, j.Pos.values, j.Strand.values)
        tp = rep_tx(assembly, pchrom, ppos, pstrand)
        j = j.assign(same_tx=(tn == tp) & (tn >= 0), slot=j.negStrategy.str.split(":").str[0],
                     method=j.negStrategy.str.split(":").str[1])
        for ds, h in j.groupby("ds", observed=True):
            rows.append(dict(ds=ds, n_neg=len(h), same_tx=round(float(h.same_tx.mean()), 4),
                             local_pool=round(float((~h.method.str.startswith("global")).mean()), 4),
                             **{f"slot_{k}": round(v, 3) for k, v in
                                h.slot.value_counts(normalize=True).items()}))
    df = pd.DataFrame(rows)
    probe_path = out / "probe_annot.tsv"
    if probe_path.exists():
        df = df.merge(pd.read_csv(probe_path, sep="\t")[["ds", "auroc", "auprc", "n_test"]], on="ds", how="left")
    df = df.sort_values("same_tx")
    df.to_csv(out / "negative_strategy.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    if "auroc" in df and df.auroc.notna().any():
        d = df.dropna(subset=["auroc"])
        print(f"\nsame-transcript share vs annotation-only AUROC: Pearson r "
              f"{np.corrcoef(d.same_tx, d.auroc)[0, 1]:+.3f} over {len(d)} pairs")
        print(f"local-pool share  vs annotation-only AUROC: Pearson r "
              f"{np.corrcoef(d.local_pool, d.auroc)[0, 1]:+.3f}")
    print(f"\nnegatives in the positive's own transcript: "
          f"{(df.same_tx * df.n_neg).sum() / df.n_neg.sum():.4f} overall")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "regions", "probe", "meta", "strategy"])
    ap.add_argument("--out", default=str(ANNOT / "audit"))
    ap.add_argument("--groups", default="", help="probe: feature groups to keep, e.g. region,seq")
    a = ap.parse_args()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.cmd == "regions":
        regions(o)
    elif a.cmd == "probe":
        probe(o, set(a.groups.split(",")) if a.groups else None)
    elif a.cmd == "meta":
        meta_cmd(o)
    elif a.cmd == "strategy":
        strategy(o)
    else:
        validate(o)
    print(f"[{time.time() - t0:.0f}s]")


