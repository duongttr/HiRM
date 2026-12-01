"""Pick and fold a handful of real sites to draw as secondary structures (figure 7c / S14).

Nothing here is invented: a site is chosen from the probe by what it is -- a modified base deep in a hairpin
loop, a modified base inside a stem, a matched control -- its own 201 nt window is folded, and the smallest
balanced sub-structure containing the site is cut out so the drawing is of a real element in a real fold
rather than a schematic.

Writes runs_h/structure/examples.json.

usage: python scripts/structure_examples.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figs"))

WIN, HALF = 201, 100
CENTRE_1001 = (1001 - 1) // 2
LETTERS = np.array(list("ACGUN"))
MAX_LEN = 110            # the largest sub-structure worth drawing at panel size


def pair_table(struct):
    """pt[i] = index of i's partner, or -1"""
    pt = [-1] * len(struct)
    stack = []
    for i, c in enumerate(struct):
        if c == "(":
            stack.append(i)
        elif c == ")":
            j = stack.pop()
            pt[i], pt[j] = j, i
    return pt


def local(struct, centre, max_len=MAX_LEN, min_len=24):
    """(lo, hi) of the smallest balanced sub-structure containing `centre` that is worth drawing.

    "Smallest" alone picks the bare hairpin loop, which for a tRNA T-loop is eleven nucleotides and reads as
    a circle with no context. So: the smallest enclosing element of at least `min_len`, and if every
    enclosing element is smaller than that, the largest of them.
    """
    stack = []
    enclosing = []
    for i, c in enumerate(struct):
        if c == "(":
            stack.append(i)
        elif c == ")":
            j = stack.pop()
            if j <= centre <= i and (i - j + 1) <= max_len:
                enclosing.append((j, i))
    big = [e for e in enclosing if (e[1] - e[0] + 1) >= min_len]
    best = (min(big, key=lambda e: e[1] - e[0]) if big
            else (max(enclosing, key=lambda e: e[1] - e[0]) if enclosing else None))
    if best:
        # no padding: an unpaired flank becomes an exterior loop, which NAView lays out as a long straight
        # line across the drawing. Cutting exactly on the enclosing pair gives one closed element.
        return best
    lo, hi = max(0, centre - max_len // 2), min(len(struct) - 1, centre + max_len // 2)
    return lo, hi


def cut(seq, struct, lo, hi):
    """the sub-sequence and a sub-structure with every pair that leaves the window opened up"""
    pt = pair_table(struct)
    out = []
    for i in range(lo, hi + 1):
        p = pt[i]
        out.append(struct[i] if (p != -1 and lo <= p <= hi) else ".")
    return seq[lo:hi + 1], "".join(out)


def main():
    import RNA
    import style

    d = pd.read_parquet(ROOT / "runs_h/structure/probe.parquet")
    prof = np.load(ROOT / "runs_h/structure/profile.npy").astype(np.float32)
    X = np.load(ROOT / "prep_h/seq_1001.npy", mmap_mode="r")

    # One example per row of the story panel 6c tells, and deliberately from three different pairs: the
    # modification with the largest positive shift, one of the two with a negative shift, and a control of
    # the first so the comparison is within one pair.
    want = [
        ("loop", (d.ds == "sacCer3__m5U") & (d.label == 1) & (d.elem == "h"),
         "m5U in a hairpin loop"),
        ("stem", (d.modType == "ac4C") & (d.label == 1) & (d.elem == "s"),
         "ac4C inside a stem"),
        ("ctrl", (d.ds == "sacCer3__m5U") & (d.label == 0) & (d.elem == "s"),
         "an unmodified U of the same pair"),
    ]
    out = []
    for kind, mask, caption in want:
        sub = d[mask]
        if not len(sub):
            print(f"  {kind}: nothing matches, skipped")
            continue
        # prefer a small, well-determined element in a well-sampled pair, and prefer variety of modification
        # the most and least accessible example of its kind, so the drawing is unambiguous
        order = sub.sort_values("up_site", ascending=(kind != "loop"))
        for _, r in order.iterrows():
            w = X[int(r.row), CENTRE_1001 - HALF: CENTRE_1001 + HALF + 1]
            if (w == 4).any():
                continue
            seq = "".join(LETTERS[w])
            fc = RNA.fold_compound(seq)
            struct, mfe = fc.mfe()
            lo, hi = local(struct, HALF)
            if not (18 <= hi - lo + 1 <= MAX_LEN):
                continue
            s2, st2 = cut(seq, struct, lo, hi)
            # strip the opened flanks: `cut` turns a pair that leaves the window into a dot, and NAView
            # lays those dangling strands out as a long straight exterior loop that crosses the drawing
            a = len(st2) - len(st2.lstrip("."))
            b = len(st2) - len(st2.rstrip("."))
            if b:
                s2, st2 = s2[a:-b], st2[a:-b]
            elif a:
                s2, st2 = s2[a:], st2[a:]
            lo += a
            if not (18 <= len(st2) <= MAX_LEN) or not (0 <= HALF - lo < len(st2)):
                continue
            out.append(dict(kind=kind, caption=caption, ds=str(r.ds), mod=str(r.modType),
                            assembly=str(r.Assembly), row=int(r.row), label=int(r.label),
                            up_site=float(r.up_site), elem=str(r.elem), mfe=float(mfe),
                            seq=s2, struct=st2, centre=HALF - lo, n=len(s2),
                            species=style.SPECIES_NAME.get(str(r.Assembly), str(r.Assembly))))
            break
    (ROOT / "runs_h/structure").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "runs_h/structure/examples.json", "w"), indent=1)
    for e in out:
        print(f"  {e['kind']:5s} {e['species']} {e['mod']}  {e['n']} nt, element {e['elem']}, "
              f"unpaired {e['up_site']:.3f}")
    print(f"wrote runs_h/structure/examples.json  ({len(out)} examples)")


if __name__ == "__main__":
    main()
