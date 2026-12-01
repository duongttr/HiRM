"""Per-site provenance of the 3.1 M positives the model trains and is tested on, for the supplementary sankey.

Joins prep_h/meta.parquet (the training store: pair, split part) to prep_h/annot/meta/positives.parquet (the
source records: databases, GEO ids, assay names) on (Assembly, Chrom, Pos, Strand, modification), and classifies
each site's evidence with the same rule as figure 2e (scripts/annot/landscape.py kind_of), so the two agree.

usage: python scripts/provenance_flows.py [--out runs_h/variants/provenance]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "annot"))
import landscape as LS                                              # noqa: E402  the figure-2 evidence rule

DB = {"RMBasev3": "RMBase v3", "m6A-Atlas-v2": "m6A-Atlas v2", "m5C-Atlas": "m5C-Atlas", "Open_ac4C": "Open-ac4C",
      "Pseudo-Atlas": "Pseudo-Atlas", "m7G-Hub-v2": "m7GHub v2"}
SPLIT = {-1: "test", 2: "validation"}


def main(out):
    m = pd.read_parquet(ROOT / "prep_h/meta.parquet",
                        columns=["label", "Assembly", "Chrom", "Pos", "Strand", "modType", "Source", "part"])
    m = m[m.label == 1].drop(columns="label")
    s = pd.read_parquet(ROOT / "prep_h/annot/meta/positives.parquet",
                        columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "gse", "tech", "n_pmid"])
    s["modType"] = s.modType.astype(str).str.split(";")
    s = s.explode("modType")
    s["modType"] = s.modType.replace(LS.MERGE)
    s = s.drop_duplicates(["Assembly", "Chrom", "Pos", "Strand", "modType"])
    s["evidence"] = [LS.kind_of([x for x in str(g or "").split(";") if x], LS.has_assay_name(t), bool(p))
                     for g, t, p in zip(s.gse, s.tech, s.n_pmid)]
    for c in ("Chrom", "Strand", "Assembly"):
        m[c], s[c] = m[c].astype(str), s[c].astype(str)
    j = m.merge(s[["Assembly", "Chrom", "Pos", "Strand", "modType", "evidence"]], how="left",
                on=["Assembly", "Chrom", "Pos", "Strand", "modType"])
    print(f"{len(m):,} positives, {j.evidence.isna().sum():,} without a source record")
    j["evidence"] = j.evidence.fillna("unrecorded")
    src = j.Source.astype(str).str.split(";")
    j["database"] = [DB.get(x[0], x[0]) if len(x) == 1 else "two or more" for x in src]
    j["split"] = j.part.map(SPLIT).fillna("training")
    f = j.groupby(["database", "evidence", "modType", "split"]).size().rename("sites").reset_index()
    Path(out).mkdir(parents=True, exist_ok=True)
    f.to_csv(Path(out) / "flows.tsv", sep="\t", index=False)
    print(f.groupby("database").sites.sum().to_string(), "\n", f.groupby("evidence").sites.sum().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_h/variants/provenance")
    main(ap.parse_args().out)
