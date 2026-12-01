"""Q14 exclusion (b): min Hamming distance of each candidate's 41-nt core to every m6A training/validation row of
prep_h (all species, positives and negatives; fold 2 = partitions 0-4, i.e. everything but the test partition -1).
Same arithmetic as panrm_train.py's dedup (one-hot cores, N matches nothing, fp16 matmul, 41 - max matches).
Writes candidates.parquet columns mm_hg38 and mm_other (min mismatches to human / other-species rows).

usage: python -I q14_homolog.py          (GPU)
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

P = Path("/CBBL/home/duongtt/rm_project/panrm")
W = Path(os.environ.get("Q14_W", P / "runs_h/q14_glori"))  # Q14_W: test dirs only
C = 500
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HALF = torch.float16 if DEV.type == "cuda" else torch.float32   # CPU only for the small test
LIMIT = int(os.environ.get("Q14_SRC_LIMIT", 0))              # test only: first N source rows


def onehot(core):                                   # [n, 41] int8 -> [n, 164] half
    oh = F.one_hot(core.long().clamp(max=4), 5)[..., :4]
    return oh.reshape(len(core), -1).to(HALF)


def min_mm(Q, S, q_tile=16384, p_tile=65536):
    """[len(Q)] int16: min Hamming distance of each core in Q to any core in S (both int8 [n, 41] CPU tensors)"""
    best = torch.zeros(len(Q), dtype=torch.float32)
    S_gpu = [onehot(S[k:k + p_tile].to(DEV)) for k in range(0, len(S), p_tile)]
    for i in range(0, len(Q), q_tile):
        q = onehot(Q[i:i + q_tile].to(DEV))
        b = torch.zeros(len(q), device=DEV, dtype=HALF)
        for s in S_gpu:
            b = torch.maximum(b, (q @ s.T).max(1).values)
        best[i:i + q_tile] = b.float().cpu()
    del S_gpu
    return (41 - best.round()).to(torch.int16).numpy()


def main():
    c = pd.read_parquet(W / "candidates.parquet")
    Xq = np.load(W / "windows.npy", mmap_mode="r")
    Q = torch.from_numpy(np.ascontiguousarray(Xq[:, C - 20:C + 21]))
    meta = pd.read_parquet(P / "prep_h/meta.parquet", columns=["row", "Assembly", "modType", "part"])
    m = meta[(meta.modType.astype(str) == "m6A") & (meta.part != -1)]
    X = np.load(P / "prep_h/seq_1001.npy", mmap_mode="r")
    out = {}
    for name, rows in (("hg38", m[m.Assembly.astype(str) == "hg38"].row.values),
                       ("other", m[m.Assembly.astype(str) != "hg38"].row.values)):
        rows = np.sort(rows)[:LIMIT] if LIMIT else np.sort(rows)
        S = np.empty((len(rows), 41), np.int8)
        for i in range(0, len(rows), 1 << 20):
            S[i:i + (1 << 20)] = X[rows[i:i + (1 << 20)], C - 20:C + 21]
        out[name] = min_mm(Q, torch.from_numpy(S))
        print(f"{name}: {len(rows):,} source rows, {int((out[name] <= 8).sum()):,} candidates within 8 mismatches",
              flush=True)
    c["mm_hg38"], c["mm_other"] = out["hg38"], out["other"]
    c.to_parquet(W / "candidates.parquet", index=False)
    near = (c.mm_hg38 <= 8) | (c.mm_other <= 8)
    rep = {f"label{l}": dict(total=int((c.label == l).sum()), homolog_hg38=int(((c.label == l) & (c.mm_hg38 <= 8)).sum()),
                             homolog_other_only=int(((c.label == l) & (c.mm_hg38 > 8) & (c.mm_other <= 8)).sum()),
                             kept=int(((c.label == l) & ~near).sum())) for l in (1, 0)}
    json.dump(rep, open(W / "homolog_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
