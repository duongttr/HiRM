"""Professor question 15: which human / mouse m6A test positives come from a single-nucleotide assay and which
were placed inside a peak (position from motif). Writes the group file for `panrm_train.py --ism_groups`.

The split is the one of manuscript/attachments/Q15_m6A_by_resolution (scripts/build_professor_attachments.py):
a positive is "single-nucleotide" if any of its techniques is in SNT; DRACH is read off the stored 1001-nt
window (centre = 500). Groups: all, snt, peak, snt_drach, snt_nodrach.

usage: python -I scripts/ism_resolution_groups.py runs_h/P/ism_resolution/groups.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SNT = {"miCLIP", "miCLIP2", "m6A-CLIP-seq", "m6A-CLIP", "m6A-CLIP/IP", "meCLIP", "MAZTER-seq", "DART-seq",
       "m6A-SAC-seq", "m6A-REF-seq", "m6ACE", "m6A-label-seq"}


def main(out):
    meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "ds", "part", "label", "Chrom", "Pos", "Strand"])
    X = np.load(ROOT / "prep_h/seq_1001.npy", mmap_mode="r")
    rows = []
    for asm in ("hg38", "mm10"):
        pr = f"{asm}__m6A"
        s = pd.read_parquet(ROOT / "prep_h/annot/meta/positives.parquet",
                            columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "tech"],
                            filters=[("Assembly", "==", asm)])
        s = s[s.modType.astype(str).str.split(";").apply(lambda l: "m6A" in l)].copy()
        for c in ["Chrom", "Strand"]:
            s[c] = s[c].astype(str)
        s["snt"] = s.tech.astype(str).str.split(r"[;,]").apply(lambda l: bool({x.strip() for x in l} & SNT))
        m = meta[(meta.ds == pr) & (meta.part == -1) & (meta.label == 1)][["row", "Chrom", "Pos", "Strand"]].copy()
        for c in ["Chrom", "Strand"]:
            m[c] = m[c].astype(str)
        m = m.merge(s[["Chrom", "Pos", "Strand", "snt"]].drop_duplicates(["Chrom", "Pos", "Strand"]),
                    on=["Chrom", "Pos", "Strand"], how="left").sort_values("row")
        k = np.asarray(X[m.row.values, 498:503])
        m["kmer"] = ["".join("ACGTN"[i] for i in r) for r in k]
        m["drach"] = m.kmer.str.fullmatch("[AGT][AG]AC[ACT]")
        groups = {"all": m, "snt": m[m.snt == True], "peak": m[m.snt == False],
                  "snt_drach": m[(m.snt == True) & m.drach], "snt_nodrach": m[(m.snt == True) & ~m.drach]}
        for g, gg in groups.items():
            rows.append(pd.DataFrame({"dataset": pr, "group": g, "row": gg.row.astype(np.int64).values}))
            print(f"{pr:10s} {g:12s} {len(gg):7d} test positives")
    G = pd.concat(rows, ignore_index=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    G.to_parquet(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
