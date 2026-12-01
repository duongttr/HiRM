"""Which databases report each positive FOR ITS OWN MODIFICATION -- the per-record attribution Table S3 needs.

Combined_positive_50001nt.parquet merges records by POSITION (Assembly, Chrom, Pos, Strand), not by modification,
so its `Source` (and the `Source` / `db` columns derived from it) is the union over every record at that position:
a human C reported as m5C by m5C-Atlas and as ac4C by Open_ac4C carries "m5C-Atlas;Open_ac4C" in BOTH pairs. The
labels are right (every record keeps its own modType); only the attribution was position-level. Here every
record of a multi-source position is read from AdditionalMetadata and only the records whose modType is the
pair's modification (A-I folded into I) are credited.

Outputs figs/data/pair_sources.tsv (pair, database, positives credited) and prep_h/annot/meta/positive_sources.parquet
(one row per meta positive: row, ds, sources_own_mod).

usage: python scripts/pair_sources.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as pds

ROOT = Path(__file__).resolve().parent.parent
COMBINED = Path("/CBBL/home/duongtt/Projects/OmniRM/rnadata/final_dataset/Combined_positive_50001nt.parquet")
KEY = ["Assembly", "Chrom", "Pos", "Strand"]

meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "ds", "Assembly", "modType", "label", "Chrom",
                                                              "Pos", "Strand", "Source"], filters=[("label", "==", 1)])
for c in ["ds", "Assembly", "modType", "Chrom", "Strand", "Source"]:
    meta[c] = meta[c].astype(str)
multi = meta[meta.Source.str.contains(";")]
print(f"{len(meta):,} positives, {len(multi):,} at a position reported by more than one database", flush=True)

d = pds.dataset(COMBINED)
t = d.to_table(columns=KEY + ["AdditionalMetadata"],
               filter=pc.match_substring(pc.field("Source"), ";")).to_pandas()
for c in ["Assembly", "Chrom", "Strand"]:
    t[c] = t[c].astype(str)
own = {}
for r in t.itertuples(index=False):
    recs = json.loads(r.AdditionalMetadata)
    s = {}
    for x in recs:
        m = "I" if x.get("modType") == "A-I" else x.get("modType")
        s.setdefault(m, set()).add(x.get("Database"))
    own[(r.Assembly, r.Chrom, r.Pos, r.Strand)] = s

def sources(row):
    if ";" not in row.Source:
        return row.Source
    s = own.get((row.Assembly, row.Chrom, row.Pos, row.Strand), {}).get(row.modType)
    return ";".join(sorted(s)) if s else "UNRESOLVED"

meta["sources_own_mod"] = [sources(r) for r in meta.itertuples(index=False)]
bad = int((meta.sources_own_mod == "UNRESOLVED").sum())
print(f"unresolved: {bad}")
meta[["row", "ds", "sources_own_mod"]].to_parquet(ROOT / "prep_h/annot/meta/positive_sources.parquet", index=False)
e = meta.assign(db=meta.sources_own_mod.str.split(";")).explode("db")
out = e.groupby(["ds", "db"]).size().rename("positives").reset_index()
(ROOT / "figs/data").mkdir(exist_ok=True)
out.to_csv(ROOT / "figs/data/pair_sources.tsv", sep="\t", index=False)
changed = meta.Source != meta.sources_own_mod
print(f"wrote figs/data/pair_sources.tsv: {len(out)} (pair, database) rows; attribution changed for "
      f"{int(changed.sum()):,} positives")
print(out[out.ds.str.startswith("hg38__")].to_string(index=False))
