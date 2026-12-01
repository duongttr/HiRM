"""Revision 2026-11-15: what the site representation and the head actually group by.

The reviewer-style question (from the co-author's comments on Fig. 4e/f): does the representation group sites by
chemistry, or by something that travels with chemistry -- species, RNA biotype, the modification itself? And does
the head's transfer to an unseen species really run through the modification component?

A. k-nearest neighbours (k = 25, cosine, in the 256-d space -- not in the UMAP) among modified test sites: the
   macro-averaged share of neighbours with the same modification / chemical class / species / biotype, each against
   a permutation baseline.
B. The transfer-relevant version: neighbours drawn ONLY from other species. Share with the same modification, against
   a baseline that permutes modification labels within each species (keeps species composition fixed).
C. The head: the effective weight vector of every pair, w_p = glob + mod + sp + pair. Mean cosine between pairs that
   share the modification but not the species, the species but not the modification, and neither. And the share of
   each component in ||w_p - glob||.

usage: python -I scripts/rev_embed_analysis.py EMBED.parquet MODEL.pt OUT_PREFIX
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figs"))
from style import MOD_CLASS  # noqa: E402

EMB, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = Path(__file__).resolve().parents[1]
K, NPERM, SEED = 25, 200, 0
CLASS = {m: c for c, ms in MOD_CLASS.items() for m in ms}
rng = np.random.default_rng(SEED)

e = pd.read_parquet(EMB)
e = e[e.label == 1].reset_index(drop=True)
zc = [c for c in e.columns if c.startswith("z")]
Z = torch.tensor(e[zc].values, dtype=torch.float32)
Z = torch.nn.functional.normalize(Z, dim=1)
sp = e.ds.str.split("__").str[0].values
mod = e.ds.str.split("__").str[1].values
cls = np.array([CLASS[m] for m in mod])
cols = json.load(open(ROOT / "prep_h/annot/cols.json"))["names"]
bt_idx = [i for i, c in enumerate(cols) if c.startswith("biotype_")]
F = np.load(ROOT / "prep_h/annot/feats.npy", mmap_mode="r")
rows = e.row.values
order = np.argsort(rows)
B = np.empty((len(rows), len(bt_idx)), np.float32)
B[order] = F[rows[order]][:, bt_idx]
biot = np.array([cols[bt_idx[j]] for j in B.argmax(1)])
n = len(e)
print(f"{n} modified sites, {len(set(e.ds))} pairs", flush=True)


def knn(mask_other_species=False):
    """indices of the K nearest neighbours of every site (self excluded; optionally other species only)"""
    out = np.empty((n, K), np.int64)
    spc = pd.factorize(sp)[0]
    spt = torch.tensor(spc)
    for i in range(0, n, 1024):
        s = Z[i:i + 1024] @ Z.T
        s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -9
        if mask_other_species:
            s[spt[i:i + 1024, None] == spt[None, :]] = -9
        out[i:i + len(s)] = s.topk(K, dim=1).indices.numpy()
    return out


def macro_share(nb, lab):
    same = (lab[nb] == lab[:, None]).mean(1)
    return pd.Series(same).groupby(lab).mean().mean()


res = {}
nb = knn()
for name, lab in [("modification", mod), ("chemical class", cls), ("species", sp), ("biotype", biot)]:
    obs = macro_share(nb, lab)
    perm = [macro_share(nb, rng.permutation(lab)) for _ in range(NPERM)]
    res[f"A_{name}"] = dict(observed=obs, perm_mean=float(np.mean(perm)), P=(1 + sum(p >= obs for p in perm)) / (1 + NPERM))
    print("A", name, res[f"A_{name}"], flush=True)

# B: neighbours from other species only; modifications present in >= 2 species
multi = pd.Series(sp).groupby(mod).nunique()
keep = np.isin(mod, multi[multi >= 2].index)
nbo = knn(mask_other_species=True)


def macro_share_sub(nb, lab, keep):
    same = (lab[nb] == lab[:, None]).mean(1)
    return pd.Series(same[keep]).groupby(lab[keep]).mean().mean()


def perm_within_species(lab):
    lab = lab.copy()
    for s in np.unique(sp):
        i = np.where(sp == s)[0]
        lab[i] = lab[rng.permutation(i)]
    return lab


for name, lab in [("modification", mod), ("chemical class", cls), ("biotype", biot)]:
    obs = macro_share_sub(nbo, lab, keep)
    perm = [macro_share_sub(nbo, perm_within_species(lab), keep) for _ in range(NPERM)]
    res[f"B_{name}"] = dict(observed=obs, perm_mean=float(np.mean(perm)), P=(1 + sum(p >= obs for p in perm)) / (1 + NPERM))
    print("B other-species", name, res[f"B_{name}"], flush=True)
# per modification, B
same = (mod[nbo] == mod[:, None]).mean(1)
res["B_per_mod"] = pd.Series(same[keep]).groupby(mod[keep]).mean().round(3).to_dict()
print("B per mod", res["B_per_mod"], flush=True)

# C: head
blob = torch.load(MODEL, map_location="cpu", weights_only=False)
sd, dsn, sps, mods = blob["state_dict"], blob["datasets"], blob["species"], blob["mods"]
if "mod_w.weight" in sd:
    g = sd["glob_w"].float()
    rowsC = []
    W = []
    for j, d in enumerate(dsn):
        a, m = d.split("__")
        wm = sd["mod_w.weight"][mods.index(m)].float()
        ws = sd["sp_w.weight"][sps.index(a)].float() if "sp_w.weight" in sd else torch.zeros_like(g)
        wd = sd["head_w.weight"][j].float() if "head_w.weight" in sd else torch.zeros_like(g)
        W.append(g + wm + ws + wd)
        rowsC.append(dict(dataset=d, species=a, mod=m, n_glob=float(g.norm()), n_mod=float(wm.norm()),
                          n_sp=float(ws.norm()), n_pair=float(wd.norm())))
    C = pd.DataFrame(rowsC)
    C.to_csv(OUT + "_head_norms.csv", index=False)
    W = torch.nn.functional.normalize(torch.stack(W), dim=1)
    S = (W @ W.T).numpy()
    a_ = np.asarray(C.species.values, dtype=object)
    m_ = np.asarray(C["mod"].values, dtype=object)
    iu = np.triu_indices(len(C), 1)
    same_m = (m_[:, None] == m_[None, :])[iu]
    same_s = (a_[:, None] == a_[None, :])[iu]
    s = S[iu]
    res["C_cos_same_mod_diff_species"] = float(s[same_m & ~same_s].mean())
    res["C_cos_same_species_diff_mod"] = float(s[~same_m & same_s].mean())
    res["C_cos_neither"] = float(s[~same_m & ~same_s].mean())
    res["C_n"] = dict(same_mod=int((same_m & ~same_s).sum()), same_sp=int((~same_m & same_s).sum()),
                      neither=int((~same_m & ~same_s).sum()))
    res["C_median_norm"] = C[["n_glob", "n_mod", "n_sp", "n_pair"]].median().round(3).to_dict()
    from scipy.stats import mannwhitneyu
    res["C_P_samemod_vs_samesp"] = float(mannwhitneyu(s[same_m & ~same_s], s[~same_m & same_s]).pvalue)
    print("C", {k: v for k, v in res.items() if k.startswith("C")}, flush=True)

json.dump(res, open(OUT + ".json", "w"), indent=1, default=float)
print("wrote", OUT + ".json")
