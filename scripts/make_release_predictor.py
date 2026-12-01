"""Generate and verify a standalone inference script for the RELEASED HiRM weights.

Round-2 question 6: the released `scripts/hirm_infer.py` builds the earlier CNN+BiLSTM model and cannot load the
released Bi-S4D weights (it raises TypeError while constructing the model). `panrm_train.py --score_seqs` can
score, but it first loads the whole benchmark, so it is useless to anyone who has only the weights.

This writes `hirm_predict.py`: one file that needs nothing but torch/numpy/pandas and a .pt. The architecture is
not re-implemented -- the class definitions are lifted VERBATIM out of panrm_train.py with `ast`, so the released
predictor cannot drift from the trained model. The four values those classes read from module scope (MODS,
SPECIES, DS_MOD, DS_SP, plus the two annotation-normalisation arrays that only size a buffer) are rebuilt from
what the checkpoint already carries. The result is then checked against the run's own saved probabilities.

usage: venvs/panrm/bin/python -I scripts/make_release_predictor.py
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "scripts/panrm_train.py"
OUT = ROOT / "manuscript/attachments/R6_release/hirm_predict.py"
WEIGHTS = ROOT / "manuscript/attachments/Q16_release/weights"
NEEDED = ["S4DConv", "BiMamba", "SSMBlock", "HiRM2"]
PAIRS_TO_CHECK = ["hg38__m6A", "sacCer3__Y", "BDGP6__Cm", "hg38__m7G"]

HEADER = '''"""Score RNA sequences with a released HiRM model. Standalone: torch, numpy, pandas and a .pt file.

  python hirm_predict.py --weights HiRM-S_seed0.pt  --input sites.csv --out scored.csv
  python hirm_predict.py --weights HiRM-ST_seed0.pt --input sites.csv --features feats.npy --out scored.csv
  python hirm_predict.py --weights HiRM-S_seed0.pt  --list-pairs

`--input` is a CSV or parquet with two columns:
  seq   the sequence centred on the candidate base: odd length, at most 1001 nt, A/C/G/U (T is accepted, any
        other character is read as N, and a shorter sequence is padded with N on both sides)
  pair  which species-modification pair to score it as, e.g. hg38__m6A. `--list-pairs` prints all 88 names.
The output is the input with a `probability` column added.

HiRM-ST also needs the 41 transcript-context features per row, as a float array saved with numpy.save in the
same row order (`--features`). For sequence alone, use the HiRM-S weights.

The model reads the central `window` nucleotides (201 in the released configuration); longer sequences are
cropped to that centre, exactly as in training.

The class definitions below are copied verbatim from scripts/panrm_train.py by scripts/make_release_predictor.py;
do not edit them here. Generated for the weights shipped with this paper and checked against the saved test
probabilities (see hirm_predict_verification.csv).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Module-level values the lifted classes read. load() fills them from the checkpoint before building the model.
# ANN_MU, ANN_SD and ANN_COLS only SIZE buffers at construction: HiRM-ST registers ann_mu, ann_sd, ann_block,
# ann_present and ann_none as buffers, so their real values arrive with the state dict a moment later. The names
# and order of the 41 transcript-context features are in annotation_columns.json beside this script.
DS_MOD = DS_SP = None
MODS, SPECIES = [], []
ANN_MU = ANN_SD = None
ANN_COLS = {"block": [], "present_cols": [], "none_col": 0}


'''

FOOTER = '''

# ---- loading and scoring --------------------------------------------------------------------------------------
def load(weights, device="cpu"):
    """returns (model, config, pair names)"""
    global DS_MOD, DS_SP, MODS, SPECIES, ANN_MU, ANN_SD
    blob = torch.load(weights, map_location=device, weights_only=False)
    cfg, pairs = blob["config"], list(blob["datasets"])
    SPECIES, MODS = list(blob["species"]), list(blob["mods"])
    dev = torch.device(device)
    DS_MOD = torch.tensor([MODS.index(p.split("__", 1)[1]) for p in pairs], device=dev)
    DS_SP = torch.tensor([SPECIES.index(p.split("__", 1)[0]) for p in pairs], device=dev)
    sd = blob["state_dict"]
    n_ann = sd["ann_mu"].numel() if "ann_mu" in sd else 0
    ANN_MU, ANN_SD = np.zeros(n_ann, np.float32), np.ones(n_ann, np.float32)
    globals()["ANN_COLS"] = {"block": [], "present_cols": [], "none_col": 0}
    model = HiRM2(cfg, len(pairs)).to(dev)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"these weights do not match this architecture: missing {list(missing)[:4]}, "
                         f"unexpected {list(unexpected)[:4]}")
    model.eval()
    return model, cfg, pairs


def encode(seqs, length=1001):
    """A/C/G/U(T) -> 0..3, anything else -> 4, centred in `length` positions, as training stores them"""
    code = np.full(256, 4, np.int8)
    for i, ch in enumerate("ACGU"):
        code[ord(ch)] = code[ord(ch.lower())] = i
    code[ord("T")] = code[ord("t")] = 3
    out = np.full((len(seqs), length), 4, np.int8)
    for i, s in enumerate(map(str, seqs)):
        if len(s) % 2 == 0 or len(s) > length:
            raise SystemExit(f"row {i}: length {len(s)}; the sequence must be odd and at most {length} nt")
        o = (length - len(s)) // 2
        out[i, o:o + len(s)] = code[np.frombuffer(s.encode(), np.uint8)]
    return torch.from_numpy(out)


def predict(model, pairs, seqs, pair_names, feats=None, batch=256, device="cpu"):
    idx = {p: i for i, p in enumerate(pair_names)}
    unknown = sorted(set(pairs) - set(idx))
    if unknown:
        raise SystemExit(f"unknown pair(s): {unknown[:5]}. --list-pairs shows the {len(pair_names)} names.")
    X = encode(seqs)
    j = torch.tensor([idx[p] for p in pairs], dtype=torch.long)
    A = None if feats is None else torch.from_numpy(np.asarray(feats, np.float32))
    dev = torch.device(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            kw = {"a": A[i:i + batch].to(dev)} if A is not None else {}
            out.append(torch.sigmoid(model(X[i:i + batch].to(dev).long(),
                                           j[i:i + batch].to(dev), **kw)).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def main():
    ap = argparse.ArgumentParser(description="Score RNA sequences with a released HiRM model.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input")
    ap.add_argument("--features", help="HiRM-ST only: .npy of the 41 transcript-context features per row")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--list-pairs", action="store_true")
    a = ap.parse_args()
    model, cfg, pair_names = load(a.weights, a.device)
    if a.list_pairs:
        print("\\n".join(pair_names))
        return
    if not (a.input and a.out):
        raise SystemExit("give --input and --out (or --list-pairs)")
    src = Path(a.input)
    q = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    for c in ("seq", "pair"):
        if c not in q.columns:
            raise SystemExit(f"{src} has no column {c!r}; it has {list(q.columns)}")
    feats = np.load(a.features) if a.features else None
    if feats is not None and len(feats) != len(q):
        raise SystemExit(f"--features has {len(feats)} rows, the input has {len(q)}")
    if getattr(model, "ann_dim", 0) and feats is None:
        raise SystemExit("these weights are HiRM-ST and need --features; use the HiRM-S weights for sequence only")
    q["probability"] = predict(model, q.pair.astype(str), q.seq, pair_names, feats, a.batch, a.device)
    if Path(a.out).suffix == ".parquet":
        q.to_parquet(a.out, index=False)
    else:
        q.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(q)} rows, window {cfg.get('window')} nt, "
          f"probability {q.probability.min():.4f}..{q.probability.max():.4f}")


if __name__ == "__main__":
    main()
'''


def extract():
    """the class definitions, verbatim, so the released predictor cannot drift from the trained model"""
    tree = ast.parse(SRC.read_text())
    lines = SRC.read_text().splitlines(keepends=True)
    found = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in NEEDED:
            found[node.name] = "".join(lines[node.lineno - 1:node.end_lineno])
    missing = [n for n in NEEDED if n not in found]
    if missing:
        raise SystemExit(f"not found in {SRC}: {missing}")
    return "\n\n".join(found[n] for n in NEEDED)


def verify():
    """the generated predictor must reproduce the run's own saved probabilities.

    The saved values came from the GPU under autocast (mixed precision); this check runs in float32 on the CPU,
    so agreement is to about 1e-3 of a probability rather than bit-exact -- the same gap appears between two GPU
    runs of the unchanged trainer. The test is therefore on the size of the difference AND on the rank
    correlation and the AUROC, which must be unchanged to four decimals.
    """
    sys.path.insert(0, str(OUT.parent))
    import importlib
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    m = importlib.import_module(OUT.stem)
    model, cfg, pairs = m.load(WEIGHTS / "HiRM-S_seed0.pt", "cpu")
    run = ROOT / "runs_h/P/final/hirm2_all_pair_final_f2_s0"
    X = np.load(ROOT / "prep_h/seq_1001.npy", mmap_mode="r")
    rows = []
    for pair in PAIRS_TO_CHECK:
        pred = pd.read_parquet(run / f"pred_{pair}.parquet")
        pred = pred.sample(min(400, len(pred)), random_state=0).sort_index()
        seqs = ["".join("ACGUN"[i] for i in X[k]) for k in pred.row.values]
        p = m.predict(model, [pair] * len(pred), seqs, pairs, batch=128)
        d = np.abs(p - pred.prob.values)
        two = pred.label.nunique() > 1
        a_old = roc_auc_score(pred.label, pred.prob) if two else np.nan
        a_new = roc_auc_score(pred.label, p) if two else np.nan
        rows.append(dict(pair=pair, n=len(pred), max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
                         spearman=float(spearmanr(p, pred.prob).statistic),
                         auroc_saved=round(float(a_old), 4), auroc_predictor=round(float(a_new), 4)))
        print(f"  {pair:14s} n={len(pred):4d}  max |diff| {d.max():.2e}  "
              f"Spearman {rows[-1]['spearman']:.6f}  AUROC {a_old:.4f} -> {a_new:.4f}")
    return pd.DataFrame(rows)


def sample_input():
    """a tiny, real input file so the example can be run as written"""
    X = np.load(ROOT / "prep_h/seq_1001.npy", mmap_mode="r")
    meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "ds", "part", "label"])
    rows = []
    for pair in ["hg38__m6A", "sacCer3__Y"]:
        g = meta[(meta.ds.astype(str) == pair) & (meta.part == -1)]
        for lab in (1, 0):
            s = g[g.label == lab].head(3)
            for r, y in zip(s.row.values, s.label.values):
                seq = "".join("ACGUN"[i] for i in X[r][400:601])      # the 201 nt the model reads
                rows.append(dict(pair=pair, seq=seq, true_label=int(y)))
    return pd.DataFrame(rows)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = HEADER + extract() + FOOTER
    ast.parse(text)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")

    q = sample_input()
    q.to_csv(OUT.parent / "example_input.csv", index=False)
    sys.path.insert(0, str(OUT.parent))
    import importlib
    m = importlib.import_module(OUT.stem)
    model, cfg, pair_names = m.load(WEIGHTS / "HiRM-S_seed0.pt", "cpu")
    q["probability"] = m.predict(model, q.pair, q.seq, pair_names, batch=32)
    q.to_csv(OUT.parent / "example_output_expected.csv", index=False)
    print(f"wrote example_input.csv and example_output_expected.csv ({len(q)} rows)")

    v = verify()
    v.to_csv(OUT.parent / "hirm_predict_verification.csv", index=False)
    bad = (v.max_abs_diff > 5e-3) | (v.spearman < 0.9999) | ((v.auroc_saved - v.auroc_predictor).abs() > 1e-4)
    if bad.any():
        raise SystemExit(f"VERIFICATION FAILED:\n{v[bad].to_string(index=False)}")
    print(f"verified: max difference {v.max_abs_diff.max():.2e}, Spearman >= {v.spearman.min():.6f}, "
          f"AUROC unchanged to 4 decimals")


if __name__ == "__main__":
    main()
