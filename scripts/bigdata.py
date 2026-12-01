"""Memory-safe helpers for the big prep_h tables, so an analysis fails with a traceback instead of being killed.

Why this exists
---------------
`prep_h/meta.parquet` has 18.8 M rows and `prep_h/annot/meta/negatives.parquet` 15.7 M. Reading either one whole,
with object-dtype strings, costs well over 10 GB. An interactive shell here is killed at roughly 8 GB with SIGKILL
(exit 137), which prints no traceback, so the cause is invisible and the work is lost.

Three rules, in order:
  1. `guard()` at the top of every analysis script. It caps the process with RLIMIT_AS, so overshooting raises
     MemoryError at the offending line instead of being killed silently.
  2. Use the readers below. They push the column list and the row filter into pyarrow and return categoricals,
     so nothing large is ever materialised as Python strings.
  3. Anything that still needs more than ~6 GB goes to Slurm:
         sbatch scripts/analysis_job.sbatch <script.py> [args...]
     which asks for 64 GB (the per-GPU ceiling on this cluster) and logs to runs_h/analysis_logs/.

usage:
    import bigdata
    bigdata.guard()                                        # first line of the script
    meta = bigdata.read_meta(["row", "ds", "label"], ds="hg38__m6A", part=-1)
    for pair, df in bigdata.iter_meta(["row", "label"]):    # one pair at a time, never all 88 at once
        ...
"""
import os
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pds

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "prep_h/meta.parquet"
NEG = ROOT / "prep_h/annot/meta/negatives.parquet"
POS = ROOT / "prep_h/annot/meta/positives.parquet"

# Columns that are low-cardinality labels. Read as categorical, never as Python strings: `ds` alone is
# 18.8 M strings = about 1.2 GB as objects against about 19 MB as int8 codes.
CATEGORICAL = ("ds", "Assembly", "modType", "Chrom", "Strand", "db", "tech", "negStrategy", "regionClass",
               "positiveRegionClass", "Source", "cell", "gse", "pmid", "region_raw")

DEFAULT_CAP_GB = 6.0


def guard(gb=None):
    """Cap this process's address space so an overshoot raises MemoryError instead of a silent SIGKILL.

    Returns the cap in GB. Skipped inside a Slurm job, where the job's own --mem is the real limit and a
    second, smaller cap would only get in the way.
    """
    if os.environ.get("SLURM_JOB_ID"):
        return None
    gb = float(os.environ.get("PANRM_MEM_CAP_GB", gb if gb is not None else DEFAULT_CAP_GB))
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = int(gb * 1024 ** 3)
    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    return gb


def _read(path, columns, filters=None):
    ds = pds.dataset(str(path))
    have = set(ds.schema.names)
    missing = [c for c in columns if c not in have]
    if missing:
        raise KeyError(f"{path.name} has no column(s) {missing}; it has {sorted(have)}")
    expr = None
    for k, v in (filters or {}).items():
        if k not in have:
            raise KeyError(f"{path.name} has no column {k!r} to filter on")
        f = pds.field(k)
        e = f.isin(list(v)) if isinstance(v, (list, tuple, set, np.ndarray)) else (f == v)
        expr = e if expr is None else (expr & e)
    t = ds.to_table(columns=list(columns), filter=expr)
    df = t.to_pandas(self_destruct=True, split_blocks=True)
    del t
    for c in df.columns:
        if c in CATEGORICAL and not isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype("category")
    return df


def read_meta(columns, **filters):
    """prep_h/meta.parquet, filtered in pyarrow. filters are column=value or column=[values]."""
    return _read(META, columns, filters)


def read_negatives(columns, **filters):
    """prep_h/annot/meta/negatives.parquet. NOTE: modType can list SEVERAL modifications, separated by ';',
    when one coordinate is a negative of more than one pair. Split it before matching a pair name, or 10,595
    pair-level negatives vanish (the professor's round-2 question 2)."""
    return _read(NEG, columns, filters)


def read_positives(columns, **filters):
    """prep_h/annot/meta/positives.parquet. modType is likewise a ';'-separated list."""
    return _read(POS, columns, filters)


def pairs():
    """the 88 pair names, cheaply (one small column read)"""
    return sorted(pd.unique(_read(META, ["ds"]).ds.astype(str)))


def iter_meta(columns, pair_list=None, **filters):
    """yield (pair, dataframe) one pair at a time, so peak memory is one pair and not the whole table"""
    for p in (pair_list or pairs()):
        yield p, _read(META, columns, dict(filters, ds=p))


def explode_mods(df, col="modType", to_pair_with=None):
    """one row per (row, modification) for the ';'-separated modType fields, with the A-I -> I rename.

    `to_pair_with`: name of an assembly column; when given, adds a `pair` column "<assembly>__<modification>".

    Works on the CATEGORIES, never on the rows: `.astype(str).str.split(";")` over 15.7 M rows builds 15.7 M
    Python lists and needs well over 8 GB, while there are only a few hundred distinct modType strings. Rows
    whose field names one modification are only relabelled; only the few multi-modification rows are copied.
    """
    out = df.copy()
    c = out[col] if isinstance(out[col].dtype, pd.CategoricalDtype) else out[col].astype("category")
    cats = list(c.cat.categories)
    split = [[m.strip() for m in str(s).split(";") if m.strip()] or [""] for s in cats]
    split = [[("I" if m == "A-I" else m) for m in lst] for lst in split]
    single = np.array([len(lst) == 1 for lst in split])
    codes = c.cat.codes.to_numpy()

    # two distinct source categories can share a first modification ("m6A" and "A-I;m6A"), so the new
    # category list is deduplicated and the codes are remapped onto it.
    uniq = pd.Index(sorted({m for lst in split for m in lst}))
    pos_of = {m: i for i, m in enumerate(uniq)}
    firsts = np.array([pos_of[lst[0]] for lst in split], dtype=np.int32)
    new_codes = np.where(codes >= 0, firsts[np.where(codes >= 0, codes, 0)], -1)
    out[col] = pd.Categorical.from_codes(new_codes, categories=uniq)
    extra = []
    for k in np.flatnonzero(~single):
        sel = out.loc[codes == k]
        for m in split[k][1:]:
            e = sel.copy()
            e[col] = pd.Categorical.from_codes(np.full(len(e), pos_of[m], np.int32), categories=uniq)
            extra.append(e)
    out = pd.concat([out] + extra, ignore_index=True) if extra else out
    if to_pair_with:
        out["pair"] = out[to_pair_with].astype(str) + "__" + out[col].astype(str)
        out["pair"] = out["pair"].astype("category")
    return out


if __name__ == "__main__":
    cap = guard()
    print(f"memory cap: {cap} GB" if cap else "inside a Slurm job: no extra cap")
    print(f"pairs: {len(pairs())}")
    m = read_meta(["row", "label"], ds="hg38__m7G", part=-1)
    print(f"hg38__m7G test rows: {len(m):,} ({int(m.label.sum()):,} positive)")
    print(f"peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:.2f} GB")
