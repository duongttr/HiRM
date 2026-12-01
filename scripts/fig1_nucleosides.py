"""Render the 16 modified nucleosides of the dataset as true skeletal structures, the modification highlighted.

Run with an interpreter that has RDKit (the panrm venv does not): the figure code only reads the PNGs this writes,
so the figure environment does not need RDKit.

    /CBBL/home/duongtt/miniconda3/envs/omnirm_mol/bin/python -I scripts/fig1_nucleosides.py figs/_icons/nucleosides

Every structure is checked twice before it is drawn: its molecular formula against the textbook value, and the
parent nucleoside it is a modification of must be a substructure of it (except where the modification replaces an
atom -- inosine, pseudouridine, dihydrouridine -- which are checked by a SMARTS of the change itself).
"""
import json
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RIB = "[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O"         # beta-D-ribofuranose, C1' first
RIBM = "[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1OC"       # 2'-O-methyl
PARENT = {"A": "Nc1ncnc2c1ncn2" + RIB, "G": "Nc1nc2c(ncn2" + RIB.replace("1", "2") + ")c(=O)[nH]1",
          "C": "Nc1ccn(" + RIB.replace("1", "2") + ")c(=O)n1", "U": "O=c1ccn(" + RIB.replace("1", "2") + ")c(=O)[nH]1"}
R2 = RIB.replace("1", "2")
R2M = RIBM.replace("1", "2")
MODS = {  # name: (SMILES, parent, expected formula, highlight SMARTS or None = atoms beyond the parent)
    "Am":    ("Nc1ncnc2c1ncn2" + RIBM, "A", "C11H15N5O4", None),
    "Cm":    ("Nc1ccn(" + R2M + ")c(=O)n1", "C", "C10H15N3O5", None),
    "Gm":    ("Nc1nc2c(ncn2" + R2M + ")c(=O)[nH]1", "G", "C11H15N5O5", None),
    "Um":    ("O=c1ccn(" + R2M + ")c(=O)[nH]1", "U", "C10H14N2O6", None),
    "m6A":   ("CNc1ncnc2c1ncn2" + RIB, "A", "C11H15N5O4", None),
    "m1A":   ("N=c1n(C)cnc2c1ncn2" + RIB, None, "C11H15N5O4", "[CH3]n"),
    "m5C":   ("Nc1nc(=O)n(" + R2 + ")cc1C", "C", "C10H15N3O5", None),
    "ac4C":  ("CC(=O)Nc1ccn(" + R2 + ")c(=O)n1", "C", "C11H15N3O6", None),
    "m7G":   ("Nc1nc2c(c(=O)[nH]1)[n+](C)cn2" + RIB, None, "C11H16N5O5+", "[CH3][n+]"),
    "m2G":   ("CNc1nc2c(ncn2" + R2 + ")c(=O)[nH]1", "G", "C11H15N5O5", None),
    "m2,2G": ("CN(C)c1nc2c(ncn2" + R2 + ")c(=O)[nH]1", None, "C12H17N5O5", "[CH3]N[CH3]"),
    "m1G":   ("Nc1nc2c(ncn2" + R2 + ")c(=O)n1C", None, "C11H15N5O5", "[CH3]n"),
    "Y":     ("O=c1[nH]cc(" + R2 + ")c(=O)[nH]1", None, "C9H12N2O6", "c-[CH;R1]"),
    "D":     ("O=C1CCN(" + R2 + ")C(=O)N1", None, "C9H14N2O6", "[CH2][CH2]"),
    "m5U":   ("Cc1cn(" + R2 + ")c(=O)[nH]c1=O", "U", "C10H14N2O6", None),
    "I":     ("O=c1[nH]cnc2c1ncn2" + RIB, None, "C10H12N4O5", "O=c"),
}
CLASS = {"Am": "2'-O-methyl", "Cm": "2'-O-methyl", "Gm": "2'-O-methyl", "Um": "2'-O-methyl",
         "m6A": "adenosine, N-methyl", "m1A": "adenosine, N-methyl", "m5C": "cytidine", "ac4C": "cytidine",
         "m7G": "guanosine", "m2G": "guanosine", "m2,2G": "guanosine", "m1G": "guanosine",
         "Y": "uridine-derived", "D": "uridine-derived", "m5U": "uridine-derived", "I": "deamination"}
HUE = {"2'-O-methyl": "#1f4fa8", "adenosine, N-methyl": "#e03131", "cytidine": "#2f9e44", "guanosine": "#9c36b5",
       "uridine-derived": "#f08c00", "deamination": "#00a7c4"}          # = figs/style.py CLASS_HUE


def _upright(m):
    """rotate the depiction so the base sits above the ribose: every glyph then reads the same way"""
    import numpy as np
    conf = m.GetConformer()
    xy = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(m.GetNumAtoms())])
    ri = m.GetRingInfo()
    sugar = set()
    for ring in ri.AtomRings():
        if len(ring) == 5 and any(m.GetAtomWithIdx(i).GetSymbol() == "O" for i in ring):
            sugar |= set(ring)
    base = set()
    for ring in ri.AtomRings():
        if not (set(ring) & sugar):
            base |= set(ring)
    v = xy[list(base)].mean(0) - xy[list(sugar)].mean(0)
    ang = np.arctan2(v[1], v[0])
    rot = np.pi / 2 - ang
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    new = (xy - xy.mean(0)) @ R.T
    from rdkit.Geometry import Point3D
    for i, (x, y) in enumerate(new):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), 0.0))


def rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for name, (smi, parent, formula, smarts) in MODS.items():
        m = Chem.MolFromSmiles(smi)
        assert m is not None, name
        f = CalcMolFormula(m)
        assert f == formula, f"{name}: formula {f}, expected {formula}"
        if smarts is None:
            p = Chem.MolFromSmiles(PARENT[parent])
            match = m.GetSubstructMatch(p)
            assert match, f"{name}: parent {parent} is not a substructure"
            hi = [a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in match]
        else:
            q = Chem.MolFromSmarts(smarts)
            match = m.GetSubstructMatch(q)
            assert match, f"{name}: the change {smarts} is not in the structure"
            hi = list(match)
        hb = [b.GetIdx() for b in m.GetBonds() if b.GetBeginAtomIdx() in hi and b.GetEndAtomIdx() in hi]
        if name in ("Am", "Cm", "Gm", "Um"):                    # the O the methyl hangs from is part of the change
            for b in m.GetBonds():
                a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if (a1 in hi) != (a2 in hi):
                    hb.append(b.GetIdx())
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(m)
        _upright(m)
        d = rdMolDraw2D.MolDraw2DCairo(460, 560)
        o = d.drawOptions()
        o.clearBackground = False
        o.bondLineWidth = 2
        o.highlightBondWidthMultiplier = 14
        o.highlightRadius = 0.42
        o.padding = 0.05
        o.addStereoAnnotation = False
        o.setAtomPalette({7: (0.15, 0.25, 0.55), 8: (0.75, 0.15, 0.10), 6: (0.2, 0.2, 0.2)})
        col = rgb(HUE[CLASS[name]]) + (0.55,)
        d.DrawMolecule(m, highlightAtoms=hi, highlightBonds=hb,
                       highlightAtomColors={i: col for i in hi}, highlightBondColors={i: col for i in hb})
        d.FinishDrawing()
        (out / f"{name.replace(',', '_')}.png").write_bytes(d.GetDrawingText())
        rep[name] = dict(smiles=smi, formula=f, highlighted_atoms=len(hi))
        print(f"{name:6s} {f:12s} highlight {len(hi)} atoms")
    (out / "structures.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
