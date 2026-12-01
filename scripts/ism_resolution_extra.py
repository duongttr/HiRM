"""Professor question 15, extra summary for the random-selection ISM (backs the table in the response).

For each pair x group, writes manuscript/attachments/Q15_m6A_by_resolution/ism_summary_random.csv with:
  n_group              test positives in the group
  call_rate            400 / (positives drawn, in random order, until 400 were called at p >= 0.5), from the run log
  c_at_plus1_group     share of ALL group positives with C at +1
  c_at_plus1_scored    the same among the 400 scored (called) sites
  mazf_share_group     share of group positives reported by MAZTER-seq or m6A-REF-seq (MazF, ACA-restricted)
  mazf_share_scored    the same among the 400 scored sites
  r_vs_peak / r_vs_peak_no_plus1   Pearson r of the +-5 nt logo with the same pair's peak logo (centre excluded;
                                   the second also excludes +1, which dominates every m6A logo)
  split_half / split_half_no_plus1 mean r between logos of two random halves of the 400 sites (200 splits)
Also writes
  ism_c_at_plus1_by_assay.csv        per pair x single-nucleotide technique: positives and share with C at +1
  ism_published_order_check.csv      for the published test-order rule ("all" group): chromosome and position range
                                     of the 400 sites, and Pearson r of its logo with the random-selection logo
usage: venvs/panrm/bin/python -I scripts/ism_resolution_extra.py
"""
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ira", ROOT / "scripts/ism_resolution_analysis.py")
ira = importlib.util.module_from_spec(spec)
sys.argv = sys.argv[:1]
spec.loader.exec_module(ira)

IN = ira.SETS["random"]
OUT = ira.OUT / "ism_summary_random.csv"
MAZF = {"MAZTER-seq", "m6A-REF-seq"}
SPAN = 5


def idx(c, plus1):
    return [c + o for o in range(-SPAN, SPAN + 1) if o != 0 and (plus1 or o != 1)]


def r(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def call_rates():
    out = {}
    for line in (IN / "run_stdout.txt").read_text().splitlines():
        m = re.search(r"ism (\S+?__m6A)__(\S+): .* first 400 called within the first (\d+)", line)
        if m:
            out[(m.group(1), m.group(2))] = 400 / int(m.group(3))
    return out


def tech_by_row():
    meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "ds", "part", "label", "Chrom", "Pos", "Strand"])
    res = []
    for asm in ("hg38", "mm10"):
        s = pd.read_parquet(ROOT / "prep_h/annot/meta/positives.parquet",
                            columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "tech"],
                            filters=[("Assembly", "==", asm)])
        s = s[s.modType.astype(str).str.split(";").apply(lambda l: "m6A" in l)].copy()
        for c in ["Chrom", "Strand"]:
            s[c] = s[c].astype(str)
        s["mazf"] = s.tech.astype(str).str.split(r"[;,]").apply(lambda l: bool({x.strip() for x in l} & MAZF))
        m = meta[(meta.ds == f"{asm}__m6A") & (meta.part == -1) & (meta.label == 1)][["row", "Chrom", "Pos", "Strand"]].copy()
        for c in ["Chrom", "Strand"]:
            m[c] = m[c].astype(str)
        m = m.merge(s[["Chrom", "Pos", "Strand", "mazf"]].drop_duplicates(["Chrom", "Pos", "Strand"]),
                    on=["Chrom", "Pos", "Strand"], how="left")
        res.append(m[["row", "mazf"]])
    return pd.concat(res).set_index("row").mazf.fillna(False)


def by_assay(X):
    meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "ds", "part", "label", "Chrom", "Pos", "Strand"])
    from importlib import util as _u
    gs = _u.spec_from_file_location("irg", ROOT / "scripts/ism_resolution_groups.py")
    irg = _u.module_from_spec(gs)
    gs.loader.exec_module(irg)
    out = []
    for asm in ("hg38", "mm10"):
        s = pd.read_parquet(ROOT / "prep_h/annot/meta/positives.parquet",
                            columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "tech"],
                            filters=[("Assembly", "==", asm)])
        s = s[s.modType.astype(str).str.split(";").apply(lambda l: "m6A" in l)].copy()
        for c in ["Chrom", "Strand"]:
            s[c] = s[c].astype(str)
        m = meta[(meta.ds == f"{asm}__m6A") & (meta.part == -1) & (meta.label == 1)][["row", "Chrom", "Pos", "Strand"]].copy()
        for c in ["Chrom", "Strand"]:
            m[c] = m[c].astype(str)
        m = m.merge(s[["Chrom", "Pos", "Strand", "tech"]].drop_duplicates(["Chrom", "Pos", "Strand"]),
                    on=["Chrom", "Pos", "Strand"], how="left").sort_values("row")
        m["c1"] = np.asarray(X[m.row.values, 501]) == 1
        m["t"] = m.tech.astype(str).str.split(r"[;,]").apply(lambda l: sorted({x.strip() for x in l} & irg.SNT))
        e = m.explode("t").dropna(subset=["t"])
        for t, gg in e.groupby("t"):
            out.append(dict(dataset=f"{asm}__m6A", technique=t, test_positives=len(gg),
                            share_c_at_plus1=round(float(gg.c1.mean()), 4)))
    return pd.DataFrame(out).sort_values(["dataset", "test_positives"], ascending=[True, False])


def published_order():
    meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "Chrom", "Pos"]).set_index("row")
    out = []
    for ds, _ in ira.SPECIES:
        t, rnd = ira.load(ira.SETS["testorder"], ds, "all"), ira.load(IN, ds, "all")
        c = t["centre"]
        mm = meta.loc[np.asarray(t["rows"])]
        for chrom, g in mm.groupby("Chrom", observed=True):
            if len(g):
                out.append(dict(dataset=ds, chrom=str(chrom), n_sites=len(g), pos_min=int(g.Pos.min()),
                                pos_max=int(g.Pos.max()),
                                r_logo_testorder_vs_random=round(r(ira.pwm(t)[idx(c, True)], ira.pwm(rnd)[idx(c, True)]), 3)))
    return pd.DataFrame(out)


def main():
    G = pd.read_parquet(ROOT / "runs_h/P/ism_resolution/groups_run.parquet")
    X = np.load(ROOT / "prep_h/seq_1001.npy", mmap_mode="r")
    mazf, cr, rng = tech_by_row(), call_rates(), np.random.default_rng(0)
    rows = []
    for ds, _ in ira.SPECIES:
        peak = ira.load(IN, ds, "peak")
        mp, c = ira.pwm(peak), peak["centre"]
        for g in ("all", "snt", "peak", "snt_nodrach"):
            rec = ira.load(IN, ds, g)
            m = ira.pwm(rec)
            grows = np.sort(G[(G.dataset == ds) & (G.group == g)].row.values)
            srows = np.asarray(rec["rows"])
            sh = {True: [], False: []}
            for _ in range(200):
                p = rng.permutation(rec["n"])
                a, b = ira.pwm(rec, p[: rec["n"] // 2]), ira.pwm(rec, p[rec["n"] // 2:])
                for k in sh:
                    sh[k].append(r(a[idx(c, k)], b[idx(c, k)]))
            rows.append(dict(
                dataset=ds, group=g, n_group=len(grows), call_rate=round(cr.get((ds, g), np.nan), 3),
                c_at_plus1_group=round(float((np.asarray(X[grows, 501]) == 1).mean()), 4),
                c_at_plus1_scored=round(float((np.asarray(X[np.sort(srows), 501]) == 1).mean()), 4),
                mazf_share_group=round(float(mazf.reindex(grows).fillna(False).mean()), 4),
                mazf_share_scored=round(float(mazf.reindex(srows).fillna(False).mean()), 4),
                r_vs_peak=round(r(m[idx(c, True)], mp[idx(c, True)]), 3),
                r_vs_peak_no_plus1=round(r(m[idx(c, False)], mp[idx(c, False)]), 3),
                split_half=round(float(np.mean(sh[True])), 3), split_half_no_plus1=round(float(np.mean(sh[False])), 3)))
    D = pd.DataFrame(rows)
    D.to_csv(OUT, index=False)
    print(D.to_string(index=False))
    print(f"wrote {OUT}")
    A = by_assay(X)
    A.to_csv(ira.OUT / "ism_c_at_plus1_by_assay.csv", index=False)
    print(A.to_string(index=False))
    P = published_order()
    P.to_csv(ira.OUT / "ism_published_order_check.csv", index=False)
    print(P.to_string(index=False))


if __name__ == "__main__":
    main()
