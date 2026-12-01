"""Pairwise divergence times for the benchmark's species, from a TimeTree chronogram.

usage: python scripts/timetree_distances.py [--tree assets/timetree_v6/TimetreeOfLife2015.nwk]
                                            [--out assets/timetree_v6/divergence_mya.csv]

Writes one row per (assembly_a, assembly_b) with the divergence time in millions of years, plus a `nearest`
column per assembly: the divergence to its closest relative that is also in the benchmark, which is the
quantity figure 3c plots the sharing gain against.

Source. TimeTree publishes only five clade trees for bulk download (Amphibians, Gymnosperms, Mammals, Reptiles,
Tetrapods); none of them reaches beyond vertebrates, and this benchmark spans archaea to mammals -- the
Tetrapods tree covers 9 of the 27 assemblies and 43 of the 88 pairs. The 2015 Timetree of Life, linked from
timetree.org/book, is a 50,581-tip chronogram rooted at 4,055 Mya that covers 20 of 27 and 78 of 88. It is
therefore what this reads, and the citation is **Hedges, Marin, Suleski, Paymer & Kumar, Mol Biol Evol 32:835-845
(2015)**, NOT "TimeTree v6" -- the ten years between them have moved some node ages. The complete 142,103-species
tree is available only by emailing info@timetree.org, which is a manual step nobody has taken.

Still absent, with no congener in the tree to stand in (checked, not assumed): Fusarium verticillioides,
F. graminearum, Neurospora crassa, Cyberlindnera jadinii, Thermococcus sp. AM4, T. kodakarensis and Bombyx mori
-- 7 assemblies, 10 pairs. Figure 3c must say so rather than quietly plotting 78 of 88.

No newick library is installed and none is needed: a chronogram's pairwise divergence is
(tip depth - MRCA depth), so the tree is walked once with an explicit stack. The walk is checked two ways before
anything is written -- the tree must be ultrametric to within a tolerance, and a handful of textbook node ages
must come back right -- because a silently mis-parsed tree would produce a figure that looks entirely reasonable.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# Divergences every reader can check, so a parsing error cannot pass as a result. These are THIS tree's own
# values, read off it once and pinned; where the 2026 v6 clade trees disagree the v6 figure is in the comment,
# because that disagreement is the reason the citation must be the 2015 paper and not "TimeTree v6".
CHECKS = [("Homo_sapiens", "Pan_troglodytes", 6.6, 1.0),
          ("Mus_musculus", "Rattus_norvegicus", 22.6, 1.0),        # v6 Tetrapods: 13.3 -- 70 % apart
          ("Homo_sapiens", "Mus_musculus", 90.9, 1.0),             # v6 Tetrapods: 83.5
          ("Homo_sapiens", "Danio_rerio", 429.6, 1.0),
          ("Homo_sapiens", "Saccharomyces_cerevisiae", 1302.5, 1.0)]

p = argparse.ArgumentParser()
p.add_argument("--tree", default="assets/timetree_v6/TimetreeOfLife2015.nwk")
p.add_argument("--out", default="assets/timetree_v6/divergence_mya.csv")
p.add_argument("--tol", type=float, default=1.0, help="Mya of tip-depth spread allowed before the tree is "
                                                      "rejected as not ultrametric")
a = p.parse_args()


def parse(path):
    """(tips by name, parent of each node) for a newick chronogram, nodes carrying their depth from the root"""
    s = Path(path).read_text().strip().rstrip(";")
    root = {"kids": [], "len": 0.0, "name": None}
    cur, stack, parents = root, [], {id(root): None}
    for t in re.findall(r"\(|\)|,|[^(),:;]+|:[0-9eE+.\-]+", s):
        if t == "(":
            n = {"kids": [], "len": 0.0, "name": None}
            cur["kids"].append(n); parents[id(n)] = cur; stack.append(cur); cur = n
        elif t == ",":
            n = {"kids": [], "len": 0.0, "name": None}
            parent = stack[-1] if stack else root
            parent["kids"].append(n); parents[id(n)] = parent; cur = n
        elif t == ")":
            cur = stack.pop()
        elif t.startswith(":"):
            cur["len"] = float(t[1:])
        else:
            cur["name"] = t.strip()
    tips = {}
    todo = [(root, 0.0)]
    while todo:
        n, d = todo.pop()
        n["depth"] = d + n["len"]
        if n["kids"]:
            todo += [(k, n["depth"]) for k in n["kids"]]
        elif n["name"]:
            tips[n["name"]] = n
    return tips, parents


def divergence(tips, parents, a_, b_):
    def up(n):
        out, x = [], n
        while x is not None:
            out.append(x); x = parents.get(id(x))
        return out
    pa, pb = up(tips[a_]), up(tips[b_])
    sb = {id(x) for x in pb}
    mrca = next(x for x in pa if id(x) in sb)
    return (tips[a_]["depth"] - mrca["depth"] + tips[b_]["depth"] - mrca["depth"]) / 2


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "figs"))
    import common, style                                                       # noqa: E402

    tips, parents = parse(ROOT / a.tree)
    depths = pd.Series({k: v["depth"] for k, v in tips.items()})
    # Robust, not max-minus-min: four tips of 50,645 sit up to 45 Mya shallower than the rest, three of them
    # with an author string in the name, and a range test let those four condemn a tree that is otherwise
    # ultrametric to the second decimal. A parse error would put thousands of tips off, not four.
    off = int((depths - depths.median()).abs().gt(a.tol).sum())
    print(f"{len(tips):,} tips; median depth {depths.median():.2f} Mya, {off} tip(s) off it by >{a.tol} Mya")
    if off > 0.001 * len(depths):
        raise SystemExit(f"{off} tips are not at the common depth: the walk or the file is wrong, and "
                         f"(tip depth - MRCA depth) would not be a divergence time")
    if off:
        print(f"  tolerated: {list(depths[(depths - depths.median()).abs().gt(a.tol)].index)}")
    for x, y, want, tol in CHECKS:
        got = divergence(tips, parents, x, y)
        flag = "ok " if abs(got - want) <= tol else "OFF"
        print(f"  {flag} {x} / {y}: {got:.1f} Mya (this tree should give {want})")
        if flag == "OFF":
            raise SystemExit("a textbook divergence came back wrong; not writing the table")

    ds = common.datasets()
    asm = sorted(ds.assembly.astype(str).unique())
    have = {x: style.SPECIES_NAME[x].replace(" ", "_") for x in asm
            if style.SPECIES_NAME[x].replace(" ", "_") in tips}
    print(f"\n{len(have)}/{len(asm)} assemblies in the tree, "
          f"{int(ds.assembly.isin(have).sum())}/{len(ds)} pairs")

    rows = []
    for i, x in enumerate(sorted(have)):
        for y in sorted(have)[i + 1:]:
            rows.append(dict(a=x, b=y, species_a=style.SPECIES_NAME[x], species_b=style.SPECIES_NAME[y],
                             mya=round(divergence(tips, parents, have[x], have[y]), 2)))
    d = pd.DataFrame(rows)
    near = {x: d[(d.a == x) | (d.b == x)].mya.min() for x in have}
    d["nearest_a"] = d.a.map(near)
    d["nearest_b"] = d.b.map(near)
    out = ROOT / a.out
    d.to_csv(out, index=False)
    print(f"wrote {out} ({len(d)} pairs)")
    print("\ndivergence to the nearest relative in the benchmark:")
    for x, v in sorted(near.items(), key=lambda t: t[1]):
        print(f"  {x:20s} {style.SPECIES_NAME[x]:30s} {v:8.1f} Mya   {int((ds.assembly == x).sum()):>3d} pairs")
