"""Zero-shot pseudouridine prediction in bacteria the model has never seen, against an independent baBID-seq map.

Source: Xu, Shen et al., eLife 2025 (article 107545), GEO GSE292335 -- bisulfite-induced-deletion sequencing of
pseudouridine in five bacteria, two growth phases (`stat`, `exp`). Tables give genomic chr, pos (1-based), strand,
an 11-nt motif centred on the site, coverage and modification fraction.

Design, fixed before any score was looked at (the nanopore-atlas design, transposed):

  species     unseen: B. cereus ATCC 14579, K. pneumoniae CR-HvKP4, P. savastanoi pv. phaseolicola 1448A (the
              paper's "P. syringae"). Seen genome: P. aeruginosa PAO1 (in the model, but with no Y pair) and E. coli
              MG1655 (the model's ASM584v2__Y pair: any site that is also a row of that pair is dropped, train or
              test, so nothing the model was fitted on is scored).
  positives   union of the two growth phases.
  negatives   U positions on the SAME strand within 1 kb of a positive -- the same operon, so expressed and
              covered -- with the IDENTICAL 5-mer, not called in either phase; up to 5 per positive.
  input       201 nt of genome, strand-aware, centred on the U. Bacteria have no introns, so a genomic window IS
              the transcript window: the junction trap of the mammalian atlas does not exist here.
  sanity      the genome's own 11-mer at the site must equal the table's `motif` column.
  scoring     --score_levels glob,mod (zero-shot) through the Y modification level, every species; E. coli
              additionally through its own ASM584v2__Y head.

usage: python -I scripts/zeroshot_bacteria_psi.py build <data_dir> <out_dir>
       python -I scripts/zeroshot_bacteria_psi.py report <out_dir>
"""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPECIES = {"BC": ("Bacillus cereus", False), "Kleb": ("Klebsiella pneumoniae", False),
           "PS": ("Pseudomonas savastanoi pv. phaseolicola", False),
           "PAO1": ("Pseudomonas aeruginosa", True), "Ecoli": ("Escherichia coli", True)}
MERGE = {"PSMM": "PS"}             # the same organism in a second medium
HALF, NEG_PER_POS, LOCAL, SEED = 100, 5, 1000, 0
COMP = str.maketrans("ACGTN", "TGCAN")


def read_fa(p):
    seq = "".join(l.strip() for l in open(p) if not l.startswith(">"))
    return seq.upper()


def window(g, pos0, strand):
    """201 nt around 0-based pos0, as RNA, on the transcript strand; N past the ends"""
    lo, hi = pos0 - HALF, pos0 + HALF + 1
    w = "N" * max(0, -lo) + g[max(lo, 0):min(hi, len(g))] + "N" * max(0, hi - len(g))
    if strand == "-":
        w = w.translate(COMP)[::-1]
    return w.replace("T", "U")


def build(data, out):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    genomes = {p.stem: read_fa(p) for p in (data / "genomes").glob("*.fa")}
    t = []
    for f in sorted(data.glob("GSE292335_Final_*_*.tsv.gz")):
        tag = f.name.split("_Final_")[1].rsplit("_", 1)[0]
        d = pd.read_csv(f, sep="\t")
        t.append(d[["chr", "pos", "ref_base", "strand", "motif"]].assign(sp=MERGE.get(tag, tag)))
    t = pd.concat(t).drop_duplicates(["sp", "chr", "pos", "strand"])
    # E. coli: drop every site that is already a row of the model's own Y pair
    meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["ds", "Pos", "Strand", "label"])
    ec = meta[meta.ds == "ASM584v2__Y"]
    known = set(zip(ec.Pos.astype(int), ec.Strand.astype(str)))
    rows, report = [], []
    for sp, g in t.groupby("sp"):
        name, seen = SPECIES[sp]
        ok, wins = [], []
        for r in g.itertuples():
            G = genomes[r.chr]
            p0 = r.pos - 1
            w11 = G[p0 - 5:p0 + 6]
            if r.strand == "-":
                w11 = w11.translate(COMP)[::-1]
            ok.append(w11 == str(r.motif).upper().replace("U", "T"))
        g = g.assign(motif_ok=ok)
        n0 = len(g)
        if sp == "Ecoli":
            leak = [(p, s) in known for p, s in zip(g.pos, g.strand)]
            g = g[~np.array(leak)]
        good = g[g.motif_ok]
        called = set(zip(good.chr, good.pos, good.strand))
        # negatives: same strand, within 1 kb of a positive, identical 5-mer, never called
        cand = {}
        for c, s in {(r.chr, r.strand) for r in good.itertuples()}:
            G = genomes[c]
            near = np.zeros(len(G), bool)
            for p in good[(good.chr == c) & (good.strand == s)].pos:
                near[max(0, p - 1 - LOCAL):p + LOCAL] = True
            base = "T" if s == "+" else "A"
            for p0 in np.flatnonzero(near & (np.frombuffer(G.encode(), np.uint8) == ord(base))):
                if (c, p0 + 1, s) in called or p0 < 2 or p0 > len(G) - 3:
                    continue
                k = G[p0 - 2:p0 + 3] if s == "+" else G[p0 - 2:p0 + 3].translate(COMP)[::-1]
                cand.setdefault(k, []).append((c, p0, s))
        negs = []
        for r in good.itertuples():
            pass
        good = good.assign(k5=[window(genomes[r.chr], r.pos - 1, r.strand)[HALF - 2:HALF + 3].replace("U", "T")
                               for r in good.itertuples()])
        for k, gg in good.groupby("k5"):
            pool = cand.get(k, [])
            take = min(len(pool), NEG_PER_POS * len(gg))
            for i in (rng.choice(len(pool), size=take, replace=False) if take else []):
                negs.append(pool[i])
        for r in good.itertuples():
            rows.append(dict(species=name, seen=seen, chr=r.chr, pos0=r.pos - 1, strand=r.strand, k5=r.k5,
                             label=1, seq=window(genomes[r.chr], r.pos - 1, r.strand)))
        for c, p0, s in negs:
            w = window(genomes[c], p0, s)
            rows.append(dict(species=name, seen=seen, chr=c, pos0=p0, strand=s, k5=w[HALF - 2:HALF + 3].replace("U", "T"),
                             label=0, seq=w))
        report.append(dict(species=name, sites=n0, motif_match=g.motif_ok.mean() if len(g) else np.nan,
                           dropped_as_training=n0 - len(g), positives=len(good), negatives=len(negs)))
        print(f"{name:42s} {n0:>5} sites, 11-mer matches {g.motif_ok.mean():.1%}, "
              f"{n0 - len(g)} dropped as training rows, {len(good)} positives, {len(negs)} negatives")
    d = pd.DataFrame(rows)
    assert (d.seq.str[HALF] == "U").all(), "a window is not centred on a U"
    d["id"] = np.arange(len(d)).astype(str)
    d.drop(columns=["seq"]).to_parquet(out / "sites.parquet", index=False)
    pd.DataFrame(report).to_csv(out / "build_report.csv", index=False)
    pd.DataFrame(dict(id=d.id, dataset="ASM584v2__Y", seq=d.seq)).to_parquet(out / "to_score.parquet", index=False)
    print(f"wrote {len(d):,} windows ({int(d.label.sum()):,} positives) over {d.species.nunique()} species")


def strat_auc(g, score, key="k5"):
    from sklearn.metrics import roc_auc_score
    num = den = 0.0
    for _, s in g.groupby(key):
        if s.label.nunique() == 2:
            num += roc_auc_score(s.label, s[score]) * s.label.sum(); den += s.label.sum()
    return num / den if den else np.nan


def report(out, nboot=500):
    out = Path(out)
    d = pd.read_parquet(out / "sites.parquet")
    seqs = pd.read_parquet(out / "to_score.parquet").set_index("id").seq
    d["seq"] = d.id.map(seqs)
    d["zs"] = d.id.map(pd.read_parquet(out / "to_score_scored_globmod.parquet").set_index("id").logit)
    d["own"] = d.id.map(pd.read_parquet(out / "to_score_scored.parquet").set_index("id").logit)
    feats = {}
    for h in (10, 25, 50, 100):
        sub = d.seq.str[HALF - h:HALF + h + 1]
        for b in "ACGU":
            feats[f"{b}_{h}"] = sub.str.count(b) / (2 * h + 1)
        feats[f"GC_{h}"] = feats[f"G_{h}"] + feats[f"C_{h}"]
    F = pd.DataFrame(feats, index=d.index)
    rng = np.random.default_rng(SEED)
    rows = []
    for sp, g in d.groupby("species"):
        P, N = g[g.label == 1], g[g.label == 0]
        bs = [strat_auc(pd.concat([P.iloc[rng.integers(0, len(P), len(P))], N.iloc[rng.integers(0, len(N), len(N))]]), "zs")
              for _ in range(nboot)]
        comp, cname = max((strat_auc(g.assign(s=sg * F.loc[g.index, c]), "s"), ("-" if sg < 0 else "+") + c)
                          for c in F.columns for sg in (1, -1))
        r = dict(species=sp, seen=bool(g.seen.iloc[0]), positives=len(P), negatives=len(N),
                 auroc_zero_shot=strat_auc(g, "zs"), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                 best_composition=comp, composition_feature=cname)
        if sp == "Escherichia coli":
            r["auroc_own_head"] = strat_auc(g, "own")
        r["beats_composition"] = r["ci_lo"] > comp
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["seen", "auroc_zero_shot"], ascending=[True, False])
    t.to_csv(out / "per_species.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    {"build": lambda: build(sys.argv[2], sys.argv[3]), "report": lambda: report(sys.argv[2])}[sys.argv[1]]()
