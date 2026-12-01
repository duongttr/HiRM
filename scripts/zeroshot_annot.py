"""HiRM-ST's 41 annotation features for the nanopore-atlas sites, computed by the TRAINING code itself.

Nothing here re-implements a feature. gffcache.build() and annot_features.build() are imported and run unchanged:
  * gffcache.build(<name>) reads the first GFF3 in ASSEMBLIES/<name>/annotation; ASSEMBLIES is pointed at a
    folder of symlinks to the Ensembl GFF3 of each species (same release as the cDNA/GTF the sites came from).
  * annot_features.build(<name>, prep, out) reads prep/meta.parquet (row, Assembly, Chrom, Pos, Strand) and
    prep/seq_1001.npy; a small "prep" is written per species with the genomic coordinate of each site (Pos
    1-based, as in prep_h) and its 1001-nt genomic window encoded A0 C1 G2 U3 N4.

Training used NCBI RefSeq GFFs; Ensembl GFF3 is the other dialect gffcache parses (Parent=transcript:..., the
Ensembl_canonical tag gives the same priority as RefSeq Select). That difference is a caveat, not a bug.

usage: python -I scripts/zeroshot_annot.py check  <work_dir>                 # wrapper reproduces prep_h rows
       python -I scripts/zeroshot_annot.py build  <zeroshot_out> <gff3_dir>  # -> annot_feats.npy aligned to
                                                                             #    zsg_to_score.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "annot"))
import annot_features as AF   # noqa: E402
import gffcache as GC         # noqa: E402

PREP = Path("/CBBL/home/duongtt/rm_project/panrm/prep_h")
# species (as in sites.parquet) -> Ensembl GFF3 file name prefix
GFF = {"dog": "Canis_lupus_familiaris.ROS_Cfam_1.0.116", "crab-eating macaque": "Macaca_fascicularis.Macaca_fascicularis_6.0.116",
       "rabbit": "Oryctolagus_cuniculus.OryCun2.0.116", "pig": "Sus_scrofa.Sscrofa11.1.116",
       "mouse": "Mus_musculus.GRCm39.116", "rat": "Rattus_norvegicus.GRCr8.116", "cow": "Bos_taurus.ARS-UCD2.0.116",
       "cat": "Felis_catus.Felis_catus_9.0.110", "sheep": "Ovis_aries_rambouillet.Oar_rambouillet_v1.0.110"}


def encode(seqs):
    code = np.full(256, 4, np.int8)
    for i, ch in enumerate("ACGU"):
        code[ord(ch)] = i
    code[ord("T")] = 3
    out = np.full((len(seqs), 1001), 4, np.int8)
    for i, s in enumerate(seqs):
        if len(s) != 1001:
            raise SystemExit(f"window {i} has length {len(s)}, need 1001")
        out[i] = code[np.frombuffer(s.encode(), np.uint8)]
    return out


def fake_prep(dirp, name, chrom, pos, strand, toks):
    dirp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(row=np.arange(len(pos), dtype=np.int64), Assembly=name, Chrom=chrom,
                      Pos=np.asarray(pos, np.int64), Strand=strand)).to_parquet(dirp / "meta.parquet", index=False)
    np.save(dirp / "seq_1001.npy", toks)


def check(work, assembly="rn6", n=5000):
    """the wrapper must give, bit for bit, the features prep_h holds for the same rows"""
    work = Path(work)
    meta = pd.read_parquet(PREP / "meta.parquet", columns=["row", "Assembly", "Chrom", "Pos", "Strand"])
    m = meta[meta.Assembly.astype(str) == assembly]
    m = m.sample(min(n, len(m)), random_state=0).sort_values("row")
    X = np.load(PREP / "seq_1001.npy", mmap_mode="r")
    fake_prep(work / "prep", assembly, m.Chrom.astype(str).values, m.Pos.values, m.Strand.astype(str).values,
              np.asarray(X[m.row.values]))
    (work / "out" / "cache").mkdir(parents=True, exist_ok=True)
    link = work / "out" / "cache" / f"{assembly}.npz"
    if not link.exists():
        link.symlink_to(PREP / "annot" / "cache" / f"{assembly}.npz")
    AF.build(assembly, work / "prep", work / "out")
    mine = np.load(work / "out" / "rows" / f"{assembly}.npz")["feat"]
    ref = np.load(PREP / "annot" / "feats.npy", mmap_mode="r")[m.row.values]
    diff = np.abs(mine - ref).max(0)
    print(f"{assembly}: {len(m):,} rows, max |diff| per column: max {diff.max():.3g}; "
          f"identical: {bool((mine == ref).all())}")
    if not (mine == ref).all():
        print("differing columns:", [AF.NAMES[i] for i in np.flatnonzero(diff > 0)])
        raise SystemExit(1)


def build(zs_out, gff_dir):
    zs_out, gff_dir = Path(zs_out), Path(gff_dir)
    work = zs_out / "annot"
    w = pd.read_parquet(zs_out / "genomic_windows.parquet")
    sites = pd.read_parquet(zs_out / "sites.parquet", columns=["id", "species"]).set_index("id").species
    w["species"] = w.id.map(sites)
    q = pd.read_parquet(zs_out / "zsg_to_score.parquet")
    pos_of = {i: k for k, i in enumerate(q.id.values)}
    feats = np.full((len(q), AF.F), np.nan, np.float32)
    asm_root = work / "assemblies"
    GC.ASSEMBLIES = asm_root
    for sp, g in w.groupby("species"):
        name = "ens_" + sp.replace(" ", "_").replace("-", "_")
        gff = gff_dir / f"{GFF[sp]}.gff3.gz"
        if not gff.exists():
            raise SystemExit(f"{sp}: {gff} missing")
        ad = asm_root / name / "annotation"
        ad.mkdir(parents=True, exist_ok=True)
        link = ad / gff.name
        if not link.exists():
            link.symlink_to(gff.resolve())
        if not (work / "out" / "cache" / f"{name}.npz").exists():
            GC.build(name, work / "out" / "cache")
        fake_prep(work / "prep" / name, name, g.chrom.astype(str).values, g.gpos.values, g.strand.astype(str).values,
                  encode(g.seq.tolist()))
        rep = AF.build(name, work / "prep" / name, work / "out")
        f = np.load(work / "out" / "rows" / f"{name}.npz")
        idx = np.array([pos_of[i] for i in g.id.values])
        feats[idx[f["row"]]] = f["feat"]
        print(f"{sp}: {len(g):,} sites, chrom unknown {rep['chrom_unknown']}, with rep tx {rep['with_rep_tx']}")
    if np.isnan(feats).any():
        raise SystemExit(f"{int(np.isnan(feats).any(1).sum()):,} sites without features")
    np.save(zs_out / "zsg_annot_feats.npy", feats)
    # the same features for the own-head file, in its own row order
    o = pd.read_parquet(zs_out / "owng_to_score.parquet")
    np.save(zs_out / "owng_annot_feats.npy", feats[[pos_of[i] for i in o.id.values]])
    print(f"wrote features for {len(q):,} + {len(o):,} windows")


if __name__ == "__main__":
    {"check": lambda: check(sys.argv[2]), "build": lambda: build(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
