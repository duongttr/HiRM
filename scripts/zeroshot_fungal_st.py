"""HiRM-ST on the fungal A-to-I sites of zeroshot_fungal_editing.py -- the same sites, the same negatives.

The HiRM-S analysis used 201-nt genomic windows; HiRM-ST also needs the 1001-nt window (gc_1001) and the 41
annotation features. Both are produced here: windows are recut at 1001 nt from the same genome (the central 201
nt must equal the stored window, checked for every site), and features come from the NCBI GenBank GFF of the
same assembly through the unchanged training code (zeroshot_annot.fake_prep -> gffcache / annot_features).

usage: python -I scripts/zeroshot_fungal_st.py build  <fungal_out> <genomes_dir> <gff_dir>
       python -I scripts/zeroshot_fungal_st.py report <fungal_out>
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zeroshot_annot as ZA                       # noqa: E402
from zeroshot_bacteria_psi import strat_auc       # noqa: E402

COMP = str.maketrans("ACGTN", "TGCAN")
SPECIES = {"Sordaria macrospora": ("GCA_000182805.2", r"contig 2\.(\d+),", "GCA_000182805.2_ASM18280v2"),
           "Pyronema confluens": ("GCA_000981605.1", r"Pcon_v1_scaffold(\d+),", "GCA_000981605.1_Pcon_v1")}


def load_fna(path, rx):
    """scaffold number -> (accession, sequence)"""
    out, key, acc, buf = {}, None, None, []
    for line in open(path):
        if line.startswith(">"):
            if key:
                out[key] = (acc, "".join(buf))
            m = re.search(rx, line)
            key, acc, buf = (m.group(1) if m else None), line[1:].split()[0], []
        elif key:
            buf.append(line.strip().upper())
    if key:
        out[key] = (acc, "".join(buf))
    return out


def window(G, p0, strand, half):
    lo, hi = p0 - half, p0 + half + 1
    w = "N" * max(0, -lo) + G[max(lo, 0):min(hi, len(G))] + "N" * max(0, hi - len(G))
    if strand == -1:
        w = w.translate(COMP)[::-1]
    return w.replace("T", "U")


def build(out, genomes, gff_dir):
    out, genomes, gff_dir = Path(out), Path(genomes), Path(gff_dir)
    d = pd.read_parquet(out / "sites.parquet")
    old = pd.read_parquet(out / "to_score.parquet").set_index("id").seq
    work = out / "annot"
    ZA.GC.ASSEMBLIES = work / "assemblies"
    seqs, feats = {}, {}
    for sp, g in d.groupby("species"):
        acc, rx, gname = SPECIES[sp]
        G = load_fna(next((genomes / acc).rglob("*.fna")), rx)
        w = [window(G[s][1], p, st, 500) for s, p, st in zip(g.sc.astype(str), g.p0, g.strand)]
        same = np.mean([x[400:601] == old[i] for x, i in zip(w, g.id)])
        if same < 1:
            raise SystemExit(f"{sp}: recut 1001-nt windows disagree with the stored 201-nt windows ({same:.4%})")
        name = "fungal_" + acc.replace(".", "_")
        ad = ZA.GC.ASSEMBLIES / name / "annotation"
        ad.mkdir(parents=True, exist_ok=True)
        gff = gff_dir / f"{gname}_genomic.gff.gz"
        if not (ad / gff.name).exists():
            (ad / gff.name).symlink_to(gff.resolve())
        if not (work / "out" / "cache" / f"{name}.npz").exists():
            ZA.GC.build(name, work / "out" / "cache")
        chrom = [G[s][0] for s in g.sc.astype(str)]
        ZA.fake_prep(work / "prep" / name, name, np.array(chrom), g.p0.values + 1,
                     np.where(g.strand.values == 1, "+", "-"), ZA.encode(w))
        rep = ZA.AF.build(name, work / "prep" / name, work / "out")
        f = np.load(work / "out" / "rows" / f"{name}.npz")
        for k, i in enumerate(g.id.values):
            seqs[i] = w[k]
        for r, x in zip(f["row"], f["feat"]):
            feats[g.id.values[r]] = x
        print(f"{sp}: {len(g):,} sites, windows identical to stored 201 nt: {same:.0%}, annotation {rep['quality']}, "
              f"with rep tx {rep['with_rep_tx']}, region {rep['region']}")
    q = pd.DataFrame(dict(id=d.id.values, seq=[seqs[i] for i in d.id.values]))
    F = np.stack([feats[i] for i in d.id.values]).astype(np.float32)
    q.assign(dataset="NC12__I").to_parquet(out / "st_to_score.parquet", index=False)
    np.save(out / "st_annot_feats.npy", F)
    print(f"wrote {len(q):,} windows and features")


def report(out, nboot=500):
    out = Path(out)
    d = pd.read_parquet(out / "sites.parquet")
    cols = {"S_zs": "to_score_scored_globmod.parquet", "S_nc12": "to_score_scored.parquet",
            "ST_zs": "st_to_score_scored_globmod_annot.parquet", "ST_nc12": "st_to_score_scored_annot.parquet"}
    for c, f in cols.items():
        d[c] = d.id.map(pd.read_parquet(out / f).set_index("id").logit)
    rng = np.random.default_rng(0)
    rows = []
    for sp, g in d.groupby("species"):
        P, N = g[g.label == 1], g[g.label == 0]
        r = dict(species=sp, positives=len(P), negatives=len(N))
        for c in cols:
            r[c] = strat_auc(g, c)
            if c.endswith("_zs"):
                bs = [strat_auc(pd.concat([P.iloc[rng.integers(0, len(P), len(P))],
                                           N.iloc[rng.integers(0, len(N), len(N))]]), c) for _ in range(nboot)]
                r[c + "_lo"], r[c + "_hi"] = np.percentile(bs, [2.5, 97.5])
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "per_species_S_ST.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    {"build": lambda: build(sys.argv[2], sys.argv[3], sys.argv[4]), "report": lambda: report(sys.argv[2])}[sys.argv[1]]()
