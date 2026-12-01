"""The per-site metadata the six source databases carry, pulled out of the JSON blob into two flat tables.

None of this becomes a model input -- see the header of annot_features.py for why. It is here to answer the
audit questions of RNA_MOD_MODEL_DESIGN_SPEC.md Part G and to make two things possible that the spec marks
[BAT BUOC] and the project cannot do without them:

  * report performance split by assay technology (spec E.2) and hold a technology out (spec A.6 Test A);
  * decide Part C (the enzyme / context vector) on measured sample attribution rather than on a guess (spec C.8).

positives.parquet   one row per site of Combined_positive: which databases called it, the assay(s), the cell
                    lines or tissues, the GEO series and samples, RMBase's score and support count.
negatives.parquet   one row per negative: the positive it was matched to, the strategy that found it, and the
                    region class the sampler itself recorded -- which is what validates the region class this
                    folder computes from the GFF, and with it the 0-based/1-based convention of `Pos`.

usage: python extract_meta.py [--out prep_h/annot/meta] [--limit N]
"""
import argparse
import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path("/CBBL/home/duongtt/Projects/OmniRM/rnadata/final_dataset")
# Only fields that actually name an assay. `source` and `resolution` were in this list for one run and filled
# it with PMIDs, GSE ids, "1bp", "Control" and "seedlings" -- hg38__m6A came out with 20,406 "technologies".
# m5C-Atlas and m6A-Atlas pack the assay into the second underscore-separated token of their combo field.
TECH_KEYS = ["seqTypeList", "Technique", "technique"]
# A publication is evidence too, and for m7G-Hub-v2 it is the ONLY identifier the record carries: its `source`
# is a PMID and it has no supportList, so without this field 89 % of m7G came out as "unrecorded", which is a
# wrong label and not a missing one. RMBase's `pubList` and Pseudo-Atlas's `PMID` are the same thing.
PMID_KEYS = ["pubList", "PMID", "source"]
TECH_COMBO = ["GSE_tech_species_cellLine_treatment_C_count_Coverage"]
SOFTWARE_KEYS = ["Software"]
CELL_KEYS = ["cellList", "Cell_Line", "Cell_line", "Tissue", "Organism"]
GSE_KEYS = ["supportList"]
GSM_KEYS = ["supportListSub"]
BATCH = 50_000


def split_list(v):
    out = set()
    for part in str(v).replace(";", ",").split(","):
        s = part.strip()
        if s and s.lower() not in ("na", "n/a", "none", "-", "null", "unknown"):
            out.add(s[:60])
    return out


def gse_from_combo(v):
    """m5C-Atlas / m6A-Atlas pack the study into one string: GSE..._tech_species_cellLine_treatment_..."""
    out = set()
    for part in str(v).replace(";", ",").split(","):
        head = part.strip().split("_")[0]
        if head.upper().startswith("GSE"):
            out.add(head)
    return out


def tech_from_combo(v):
    """GSE123_MeRIP-seq_human_HeLa_... -> MeRIP-seq (the second token of the atlases' packed string)"""
    out = set()
    for part in str(v).replace(";", ",").split(","):
        bits = part.strip().split("_")
        if len(bits) > 1 and bits[0].upper().startswith("GSE") and bits[1]:
            out.add(bits[1][:40])
    return out


def positives(out_dir, limit):
    t0 = time.time()
    pf = pq.ParquetFile(SRC / "Combined_positive_50001nt.parquet")
    cols = ["Assembly", "Chrom", "Pos", "Strand", "modType", "Source", "AdditionalMetadata"]
    schema = pa.schema([("Assembly", pa.string()), ("Chrom", pa.string()), ("Pos", pa.int64()),
                        ("Strand", pa.string()), ("modType", pa.string()), ("Source", pa.string()),
                        ("db", pa.string()), ("tech", pa.string()), ("n_tech", pa.int16()),
                        ("cell", pa.string()), ("n_cell", pa.int16()), ("gse", pa.string()),
                        ("n_gse", pa.int16()), ("n_gsm", pa.int16()), ("support_num", pa.int32()),
                        ("score", pa.float32()), ("region_raw", pa.string()),
                        ("pmid", pa.string()), ("n_pmid", pa.int16())])
    done = 0
    with pq.ParquetWriter(out_dir / "positives.parquet", schema, compression="zstd") as w:
        for batch in pf.iter_batches(batch_size=BATCH, columns=cols):
            d = batch.to_pydict()
            rec = {k: [] for k in ("db", "tech", "n_tech", "cell", "n_cell", "gse", "n_gse", "n_gsm",
                                   "support_num", "score", "region_raw", "pmid", "n_pmid")}
            for blob in d["AdditionalMetadata"]:
                dbs, tech, cell, gse, gsm, region = set(), set(), set(), set(), set(), set()
                pmid = set()
                support, score = 0, 0.0
                try:
                    items = json.loads(blob)
                except Exception:
                    items = []
                if isinstance(items, dict):
                    items = [items]
                for it in items:
                    dbs.add(str(it.get("Database", "")))
                    md = it.get("metadata") or {}
                    for k in TECH_KEYS:
                        if md.get(k):
                            tech |= split_list(md[k])
                    for k in CELL_KEYS:
                        if md.get(k):
                            cell |= split_list(md[k])
                    for k in GSE_KEYS:
                        if md.get(k):
                            gse |= split_list(md[k])
                    for k in GSM_KEYS:
                        if md.get(k):
                            gsm |= split_list(md[k])
                    for k in TECH_COMBO:
                        if md.get(k):
                            gse |= gse_from_combo(md[k])
                            tech |= tech_from_combo(md[k])
                    for k in SOFTWARE_KEYS:
                        if md.get(k):
                            tech |= {f"software:{t}" for t in split_list(md[k])}
                    for k in PMID_KEYS:
                        if md.get(k):
                            pmid |= {t for t in split_list(md[k]) if t.isdigit() and 6 <= len(t) <= 9}
                    if md.get("Region"):
                        region |= split_list(md["Region"])
                    try:
                        support = max(support, int(float(md.get("supportNum", 0) or 0)))
                    except Exception:
                        pass
                    try:
                        score = max(score, float(md.get("Score", 0) or 0))
                    except Exception:
                        pass
                rec["db"].append(";".join(sorted(dbs)))
                rec["tech"].append(";".join(sorted(tech))[:300])
                rec["n_tech"].append(len(tech))
                rec["cell"].append(";".join(sorted(cell))[:300])
                rec["n_cell"].append(len(cell))
                rec["gse"].append(";".join(sorted(gse))[:300])
                rec["n_gse"].append(len(gse))
                rec["n_gsm"].append(len(gsm))
                rec["support_num"].append(support)
                rec["score"].append(score)
                rec["region_raw"].append(";".join(sorted(region))[:120])
                rec["pmid"].append(";".join(sorted(pmid))[:200])
                rec["n_pmid"].append(len(pmid))
            w.write_table(pa.table({**{k: d[k] for k in cols[:6]}, **rec}, schema=schema))
            done += len(d["Pos"])
            if limit and done >= limit:
                break
            if (done // BATCH) % 20 == 0:
                print(f"  positives {done:,} ({time.time() - t0:.0f}s)", flush=True)
    print(f"positives: {done:,} rows, {time.time() - t0:.0f}s", flush=True)


def negatives(out_dir, limit):
    t0 = time.time()
    pf = pq.ParquetFile(SRC / "negatives_Combined_positive_1to5.parquet")
    cols = ["Assembly", "Chrom", "Pos", "Strand", "modType", "AdditionalMetadata"]
    schema = pa.schema([("Assembly", pa.string()), ("Chrom", pa.string()), ("Pos", pa.int64()),
                        ("Strand", pa.string()), ("modType", pa.string()), ("regionClass", pa.string()),
                        ("positiveRegionClass", pa.string()), ("negStrategy", pa.string()),
                        ("matchedPositive", pa.string()), ("localPool", pa.string())])
    done = 0
    with pq.ParquetWriter(out_dir / "negatives.parquet", schema, compression="zstd") as w:
        for batch in pf.iter_batches(batch_size=BATCH, columns=cols):
            d = batch.to_pydict()
            rec = {k: [] for k in ("regionClass", "positiveRegionClass", "negStrategy", "matchedPositive",
                                   "localPool")}
            for blob in d["AdditionalMetadata"]:
                try:
                    md = json.loads(blob)
                except Exception:
                    md = {}
                if isinstance(md, list):
                    md = md[0] if md else {}
                for k in rec:
                    rec[k].append(str(md.get(k, ""))[:80])
            w.write_table(pa.table({**{k: d[k] for k in cols[:5]}, **rec}, schema=schema))
            done += len(d["Pos"])
            if limit and done >= limit:
                break
            if (done // BATCH) % 40 == 0:
                print(f"  negatives {done:,} ({time.time() - t0:.0f}s)", flush=True)
    print(f"negatives: {done:,} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/CBBL/home/duongtt/rm_project/panrm/prep_h/annot/meta")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    positives(out, a.limit)
    negatives(out, a.limit)
