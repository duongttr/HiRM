"""Zero-shot A-to-I editing prediction in fungi the model has never seen, against an independent RNA-seq study.

Source: Teichert et al. 2017, Genome Biol Evol 9:855 (doi 10.1093/gbe/evx052). Tables S2 (Sordaria macrospora
k-hell) and S3 (Pyronema confluens CBS100304), the authors' own curated sheets of sexual-development-specific
A-to-I sites: `wt_proto_only_AI` (410 sites, wild-type protoperithecia only, two replicates) and
`sex_only_A_to_I_(1)` (2,772 sites, both sex samples and neither vegetative one). Genomic scaffold, position and
strand are given; bases are written in transcript sense.

Why these fungi: the model's three fungal I pairs (N. crassa, F. graminearum, F. verticillioides) are its
strongest modification beyond the motif -- 5-mer-stratified AUROC 0.84-0.87 in-distribution. Sordaria is a
Sordariales like Neurospora; Pyronema is a Pezizomycete, far from all three.

Design, fixed before any score was looked at (as for the mammalian and bacterial tests):

  positives   the authors' curated sheets above, sites whose genome base (transcript sense) is A.
  negatives   A positions on the same strand within 1 kb of a positive, with the IDENTICAL 5-mer, that were not
              reported as a putative editing site of ANY type in ANY sample; up to 5 per positive.
  input       201 nt of GENOME centred on the A, strand-aware -- the same kind of window the model was trained on
              for its fungal pairs, so no junction trap.
  scoring     zero-shot (--score_levels glob,mod, through the I modification level); and, to test whether a close
              relative's head helps, the full head of NC12__I (N. crassa).

usage: python -I scripts/zeroshot_fungal_editing.py build <data_dir> <out_dir>
       python -I scripts/zeroshot_fungal_editing.py report <out_dir>
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zeroshot_bacteria_psi import strat_auc            # noqa: E402  -- one definition of the metric

HALF, NEG_PER_POS, LOCAL, SEED = 100, 5, 1000, 0
COMP = str.maketrans("ACGTN", "TGCAN")
SPECIES = {  # name: (table, curated sheet, genome accession, header regex for the scaffold number)
    "Sordaria macrospora": ("Table_S2.xlsx", "wt_proto_only_AI", "GCA_000182805.2", r"contig 2\.(\d+),"),
    "Pyronema confluens": ("Table_S3.xlsx", "sex_only_A_to_I_(1)", "GCA_000981605.1", r"Pcon_v1_scaffold(\d+),"),
}


def load_fna(path, rx):
    out, name, buf = {}, None, []
    for line in open(path):
        if line.startswith(">"):
            if name:
                out[name] = "".join(buf)
            m = re.search(rx, line)
            name, buf = (m.group(1) if m else None), []
        elif name:
            buf.append(line.strip().upper())
    if name:
        out[name] = "".join(buf)
    return out


def read_sheet(path, sheet):
    x = pd.read_excel(path, sheet_name=sheet, header=None)
    hdr = next(i for i in range(15) if "locus_tag" in [str(v).strip() for v in x.iloc[i].tolist()])
    y = pd.read_excel(path, sheet_name=sheet, header=hdr)
    y.columns = [str(c).strip() for c in y.columns]
    return y.dropna(subset=["locus_tag"])


def window(G, p0, strand):
    lo, hi = p0 - HALF, p0 + HALF + 1
    w = "N" * max(0, -lo) + G[max(lo, 0):min(hi, len(G))] + "N" * max(0, hi - len(G))
    if strand == -1:
        w = w.translate(COMP)[::-1]
    return w.replace("T", "U")


def build(data, out):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows, report = [], []
    for name, (tab, sheet, acc, rx) in SPECIES.items():
        G = load_fna(next((data / "genomes" / acc).rglob("*.fna")), rx)
        pos = read_sheet(data / "supp/evx052_Supp" / tab, sheet)
        # every position reported as a putative site of any kind, in any sample: never a negative
        reported = set()
        for sh in pd.ExcelFile(data / "supp/evx052_Supp" / tab).sheet_names[1:]:
            try:
                y = read_sheet(data / "supp/evx052_Supp" / tab, sh)
            except StopIteration:
                continue
            if {"scaffold", "position on scaffold"} <= set(y.columns):
                y = y[pd.to_numeric(y.scaffold, errors="coerce").notna()]
                reported |= set(zip(y.scaffold.astype(int).astype(str), y["position on scaffold"].astype(int)))
        pos = pos.assign(sc=pos.scaffold.astype(int).astype(str), p0=pos["position on scaffold"].astype(int) - 1,
                         st=pos.strand.astype(int))
        base = [G[s][p] if s in G and p < len(G[s]) else "N" for s, p in zip(pos.sc, pos.p0)]
        base = [b if st == 1 else b.translate(COMP) for b, st in zip(base, pos.st)]
        pos = pos.assign(ok=np.array(base) == "A")
        good = pos[pos.ok]
        good = good.assign(k5=[window(G[s], p, st)[HALF - 2:HALF + 3] for s, p, st in zip(good.sc, good.p0, good.st)])
        cand = {}
        for (s, st), g in good.groupby(["sc", "st"]):
            seq = G[s]
            near = np.zeros(len(seq), bool)
            for p in g.p0:
                near[max(0, p - LOCAL):p + LOCAL + 1] = True
            want = "A" if st == 1 else "T"
            for p in np.flatnonzero(near & (np.frombuffer(seq.encode(), np.uint8) == ord(want))):
                if (s, p + 1) in reported or p < 2 or p > len(seq) - 3:
                    continue
                cand.setdefault(window(seq, p, st)[HALF - 2:HALF + 3], []).append((s, p, st))
        negs = []
        for k, g in good.groupby("k5"):
            pool = cand.get(k, [])
            take = min(len(pool), NEG_PER_POS * len(g))
            for i in (rng.choice(len(pool), size=take, replace=False) if take else []):
                negs.append(pool[i])
        for r in good.itertuples():
            rows.append(dict(species=name, sc=r.sc, p0=r.p0, strand=r.st, k5=r.k5, label=1,
                             feature=r.feature, seq=window(G[r.sc], r.p0, r.st)))
        for s, p, st in negs:
            w = window(G[s], p, st)
            rows.append(dict(species=name, sc=s, p0=p, strand=st, k5=w[HALF - 2:HALF + 3], label=0, feature=None, seq=w))
        report.append(dict(species=name, curated_sites=len(pos), genome_A=pos.ok.mean(), positives=len(good),
                           negatives=len(negs)))
        print(f"{name:20s} {len(pos)} curated sites, genome base is A for {pos.ok.mean():.1%}, "
              f"{len(good)} positives, {len(negs)} negatives")
    d = pd.DataFrame(rows)
    assert (d.seq.str[HALF] == "A").all(), "a window is not centred on an A"
    d["id"] = np.arange(len(d)).astype(str)
    d.drop(columns=["seq"]).to_parquet(out / "sites.parquet", index=False)
    pd.DataFrame(report).to_csv(out / "build_report.csv", index=False)
    s = pd.DataFrame(dict(id=d.id, seq=d.seq))
    s.assign(dataset="NC12__I").to_parquet(out / "to_score.parquet", index=False)
    print(f"wrote {len(d):,} windows ({int(d.label.sum()):,} positives)")


def report(out, nboot=500):
    out = Path(out)
    d = pd.read_parquet(out / "sites.parquet")
    d["seq"] = d.id.map(pd.read_parquet(out / "to_score.parquet").set_index("id").seq)
    d["zs"] = d.id.map(pd.read_parquet(out / "to_score_scored_globmod.parquet").set_index("id").logit)
    d["nc12"] = d.id.map(pd.read_parquet(out / "to_score_scored.parquet").set_index("id").logit)
    feats = {}
    for h in (10, 25, 50, 100):
        sub = d.seq.str[HALF - h:HALF + h + 1]
        for b in "ACGU":
            feats[f"{b}_{h}"] = sub.str.count(b) / (2 * h + 1)
        feats[f"GC_{h}"] = feats[f"G_{h}"] + feats[f"C_{h}"]
    F = pd.DataFrame(feats, index=d.index)
    d = d.rename(columns={"k5": "k5"})
    rng = np.random.default_rng(SEED)
    rows = []
    for sp, g in d.groupby("species"):
        P, N = g[g.label == 1], g[g.label == 0]
        bs = [strat_auc(pd.concat([P.iloc[rng.integers(0, len(P), len(P))], N.iloc[rng.integers(0, len(N), len(N))]]), "zs")
              for _ in range(nboot)]
        comp, cname = max((strat_auc(g.assign(s=sg * F.loc[g.index, c]), "s"), ("-" if sg < 0 else "+") + c)
                          for c in F.columns for sg in (1, -1))
        r = dict(species=sp, positives=len(P), negatives=len(N), auroc_zero_shot=strat_auc(g, "zs"),
                 ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), auroc_neurospora_head=strat_auc(g, "nc12"),
                 best_composition=comp, composition_feature=cname)
        r["beats_composition"] = r["ci_lo"] > comp
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "per_species.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    {"build": lambda: build(sys.argv[2], sys.argv[3]), "report": lambda: report(sys.argv[2])}[sys.argv[1]]()
