"""Pairwise divergence times for the benchmark's species, from TimeTree's public pairwise API.

usage: python scripts/timetree_api.py [--out assets/timetree_api/divergence_mya.csv] [--sleep 0.4]

Why this exists beside scripts/timetree_distances.py, which reads a downloaded chronogram. The 2015 Timetree of
Life covers 20 of the benchmark's 27 assemblies and 78 of its 88 pairs; the 7 that are missing (two Fusarium,
two Thermococcus, Neurospora crassa, Cyberlindnera jadinii, Bombyx mori) have no congener in that tree to stand
in, and the complete 142,103-species tree is available only by emailing timetree.org. The API needs no tree, no
account and no email: it answers one (taxid, taxid) pair at a time out of TimeTree's own store, which is where
the website's numbers come from. Measured 2026-11-04: Bombyx mori is in it, so is every other missing species.

It also returns two things the newick cannot: the 95 % confidence interval of each estimate and how many
published studies it rests on. A panel can then draw an interval instead of a bare number, and can say that
human-chimp rests on 100+ studies while an archaeal pair rests on one.

The catch this script exists to handle honestly: the API is TimeTree 5/6 and the downloaded chronogram is 2015,
and they disagree -- mouse-rat is 13.3 Mya in v6 against 22.6 in the 2015 tree, a 70 % gap. Mixing them inside
one figure would be indefensible, so this pulls ALL 351 pairs from one source and prints the comparison against
the 2015 tree on the 190 pairs they share. Which source the figure uses is then a decision made with the
numbers in hand; nothing here chooses it.

Taxids come from NCBI E-utilities (tool=panrm, no email -- the user's address is not sent to a service that does
not need it) and are cross-checked against the eight taxids already recorded in figs/style.py. A mismatch there
is fatal: it would mean one of the two sources is naming a different organism.
"""
import argparse
import json
import re
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figs"))
import style  # noqa: E402

UA = "panrm-figure-script/1.0"
# This venv's python reports ssl.get_default_verify_paths().cafile == None, so urllib has no trust store and
# every https request dies with CERTIFICATE_VERIFY_FAILED while curl, which finds the system bundle, works. The
# fix is to hand it that same bundle -- NOT to disable verification, which would make a silent man-in-the-middle
# indistinguishable from a working query.
_CA = "/etc/ssl/certs/ca-certificates.crt"
CTX = (ssl.create_default_context(cafile=_CA)
       if not ssl.get_default_verify_paths().cafile and os.path.exists(_CA)
       else ssl.create_default_context())
# the taxids written into figs/style.py when those assemblies were identified; used as a gate, not a source
PINNED = {"ASM24013v3": 229533, "ASM14955v1": 334819, "ASM676v1": 208964, "ASM15162v1": 7091,
          "ASM996v1": 69014, "ASM15120v2": 246969, "ASM27560v1": 1185654, "JCVI_TTA1_2": 312017}
# Loose bounds, not the 2015 tree's own values: this source is a different tree and is expected to disagree with
# it. These are wide enough that any textbook would pass and a mis-paired taxid would not.
SANITY = [("Homo sapiens", "Pan troglodytes", 4, 14), ("Mus musculus", "Rattus norvegicus", 8, 30),
          ("Homo sapiens", "Mus musculus", 65, 105), ("Homo sapiens", "Danio rerio", 390, 470),
          ("Homo sapiens", "Saccharomyces cerevisiae", 900, 1700)]

p = argparse.ArgumentParser()
p.add_argument("--out", default="assets/timetree_api/divergence_mya.csv")
p.add_argument("--cache", default="assets/timetree_api/raw_pairwise.json")
p.add_argument("--sleep", type=float, default=0.4, help="seconds between requests")
p.add_argument("--compare", default="assets/timetree_v6/divergence_mya.csv")
a = p.parse_args()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)


def get(url, tries=3, quiet_codes=(400, 404, 500)):
    """text of a GET, or None. An HTTP status in quiet_codes is a definitive answer from the service -- this API
    returns 500 for a pair it has no estimate for -- so it is NOT retried and NOT reported as a failure."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in quiet_codes:
                return None
            if k == tries - 1:
                print(f"    http {e.code} after {tries}: {url}", flush=True)
                return None
            time.sleep(1.5 * (k + 1))
        except Exception as e:
            if k == tries - 1:
                print(f"    failed after {tries}: {url}  ({e})", flush=True)
                return None
            time.sleep(1.5 * (k + 1))


def lineage(tid):
    """(scientific name, [taxid of every ancestor] + [tid]) from NCBI efetch"""
    q = urllib.parse.urlencode({"db": "taxonomy", "id": tid, "retmode": "xml", "tool": "panrm"})
    r = get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + q)
    if not r:
        return None, []
    name = re.search(r"<ScientificName>([^<]+)</ScientificName>", r)
    return (name.group(1) if name else None), [int(x) for x in re.findall(r"<TaxId>(\d+)</TaxId>", r)]


def taxid(name):
    """NCBI taxonomy id of a scientific name; None if the search is not unique"""
    q = urllib.parse.urlencode({"db": "taxonomy", "term": f'"{name}"', "retmode": "json", "tool": "panrm"})
    r = get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + q)
    if not r:
        return None
    ids = json.loads(r).get("esearchresult", {}).get("idlist", [])
    return int(ids[0]) if len(ids) == 1 else (int(ids[0]) if ids else None)


# ---------------------------------------------------------------------------------------------- taxids
asm = sorted(style.SPECIES_NAME)
print(f"resolving {len(asm)} taxids from NCBI")
ids, bad = {}, []
for x in asm:
    t = taxid(style.SPECIES_NAME[x])
    ids[x] = t
    flag = ""
    if x in PINNED and t != PINNED[x]:
        # figs/style.py records the taxid of the ASSEMBLY, which for a microbe is a strain (Pseudomonas
        # aeruginosa PAO1 = 208964, not the species 287). TimeTree is a species-level tree, so the species id is
        # what the API must be given -- but only after NCBI confirms that the pinned id really sits under it.
        nm, lin = lineage(PINNED[x])
        under = t in lin
        flag = (f"  style.py {PINNED[x]} = {nm}, a strain under it" if under
                else f"  !! style.py says {PINNED[x]} = {nm}, NOT under {t}")
        if not under:
            bad.append(x)
    elif x in PINNED:
        flag = "  == style.py"
    print(f"  {x:<18}{style.SPECIES_NAME[x]:<32}{t}{flag}")
if bad:
    sys.exit(f"taxid mismatch against figs/style.py for {bad}; refusing to query with a wrong organism")
miss = [x for x in asm if not ids[x]]
if miss:
    sys.exit(f"no taxid for {miss}")

# ---------------------------------------------------------------------------------------------- pairwise
cache = json.loads(Path(a.cache).read_text()) if Path(a.cache).exists() else {}
pairs = [(asm[i], asm[j]) for i in range(len(asm)) for j in range(i + 1, len(asm))]
print(f"\nquerying {len(pairs)} pairs ({len(cache)} already cached)")
for n, (x, y) in enumerate(pairs, 1):
    key = f"{ids[x]}_{ids[y]}"
    if key in cache:
        continue
    r = get(f"https://timetree.org/api/pairwise/{ids[x]}/{ids[y]}")
    cache[key] = r
    if n % 25 == 0:
        print(f"  {n}/{len(pairs)}  {sum(v is not None for v in cache.values())} with data", flush=True)
        Path(a.cache).write_text(json.dumps(cache, indent=0))      # survive a kill
    time.sleep(a.sleep)
Path(a.cache).write_text(json.dumps(cache, indent=0))

rows, empty = [], []
for x, y in pairs:
    r = cache.get(f"{ids[x]}_{ids[y]}")
    lines = [l for l in (r or "").strip().splitlines() if l.strip()]
    if len(lines) < 2:
        empty.append((x, y))
        continue
    f = lines[1].split(",")
    rows.append(dict(a=x, b=y, species_a=style.SPECIES_NAME[x], species_b=style.SPECIES_NAME[y],
                     taxid_a=ids[x], taxid_b=ids[y], mya=float(f[5]), ci_low=float(f[6]) if f[6] else float("nan"),
                     ci_high=float(f[7]) if f[7] else float("nan"),
                     adjusted_mya=float(f[8]) if len(f) > 8 and f[8] else float("nan"), n_studies=int(f[4])))
d = pd.DataFrame(rows)
print(f"\n{len(d)} of {len(pairs)} species pairs have an estimate; {len(empty)} do not")
if empty:
    from collections import Counter
    c = Counter([x for pr in empty for x in pr])
    print("  assemblies appearing in a pair with no estimate:")
    for x, k in c.most_common():
        print(f"    {x:<18}{style.SPECIES_NAME[x]:<32}{k:>3} of {len(asm) - 1} partners")

# ---------------------------------------------------------------------------------------------- gates
print("\nsanity (wide bounds, not the 2015 tree's values):")
ok = True
for sa, sb, lo, hi in SANITY:
    m = d[((d.species_a == sa) & (d.species_b == sb)) | ((d.species_a == sb) & (d.species_b == sa))]
    if not len(m):
        print(f"  {sa} - {sb}: NOT IN THE SET"); ok = False; continue
    v = float(m.mya.iloc[0])
    good = lo <= v <= hi
    ok &= good
    print(f"  {sa} - {sb}: {v:8.1f} Mya  [{lo}, {hi}]  {'ok' if good else 'OUT OF RANGE'}")
if not ok:
    sys.exit("sanity gate failed; nothing written")

# nearest relative inside the benchmark, the quantity figure 3 plots the sharing gain against
near = {}
for x in asm:
    m = d[(d.a == x) | (d.b == x)]
    near[x] = float(m.mya.min()) if len(m) else float("nan")
d["nearest_a"] = d.a.map(near)
d["nearest_b"] = d.b.map(near)
d.to_csv(a.out, index=False)
print(f"\nwrote {a.out}")

# ---------------------------------------------------------------------------------------------- comparison
if Path(a.compare).exists():
    o = pd.read_csv(a.compare)
    k = d.merge(o[["a", "b", "mya"]], on=["a", "b"], suffixes=("_api", "_2015"))
    k["ratio"] = k.mya_api / k.mya_2015
    print(f"\nagainst the 2015 chronogram on {len(k)} shared pairs:")
    print(f"  Spearman {k.mya_api.corr(k.mya_2015, method='spearman'):.4f}   "
          f"Pearson {k.mya_api.corr(k.mya_2015):.4f}")
    print(f"  api/2015 ratio: median {k.ratio.median():.3f}, 10th {k.ratio.quantile(.1):.3f}, "
          f"90th {k.ratio.quantile(.9):.3f}")
    w = k.reindex(k.ratio.sub(1).abs().sort_values(ascending=False).index).head(8)
    print("  furthest apart:")
    for r in w.itertuples():
        print(f"    {r.species_a[:22]:<22} {r.species_b[:22]:<22} api {r.mya_api:8.1f}  2015 {r.mya_2015:8.1f}"
              f"  x{r.ratio:.2f}")
    print(f"\n  levels (rounded to 0.1 Mya): api {d.mya.round(1).nunique()}, 2015 {o.mya.round(1).nunique()}")
    print(f"  pairs of the 88 covered: api {len(d)} of 351 species pairs; see fig3 for the dataset-pair count")
