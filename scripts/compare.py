"""One comparison table over the experiments of a runs directory (single fold), PanRM-BiLSTM (E1) as the reference.

usage: python compare.py RUNS_DIR [--fold 0]   (writes RUNS_DIR/comparison_f<fold>.csv and comparison_per_dataset_f<fold>.csv)

Rows: every model with a results.csv for that fold. Datasets without a trained model (no training pairs) count as
missing for that model; wins and Wilcoxon use the datasets both models scored.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

p = argparse.ArgumentParser()
p.add_argument("runs")
p.add_argument("--fold", default="0", help="0..4, or full for the all-folds models")
a = p.parse_args()
R = Path(a.runs)
REF = f"cnnbilstm_all_pair_f{a.fold}_s0"
LABEL = {f"cnnbilstm_all_pair_f{a.fold}_s0": "PanRM-BiLSTM (E1)", f"pairnet_all_pair_f{a.fold}_s0": "PanRM-Transformer (E4)",
         f"gatednet_all_pair_f{a.fold}_s0": "PanRM-Gated (E4)", f"cnnbilstm_none_pair_f{a.fold}_s0": "CNN-BiLSTM per dataset (E2)",
         f"cnn_f{a.fold}": "CNN baseline (E3)", f"rnafm_all_pair_f{a.fold}_s0": "RNA-FM frozen + PanRM head (E8)", f"rnafm_ft_all_pair_f{a.fold}_s0": "RNA-FM fine-tuned + PanRM head (E9)", f"cnnbilstm_all_pair_kd_f{a.fold}_s0": "PanRM-BiLSTM + per-dataset FM teacher (E11)", f"cnnbilstm_all_pair_hier_f{a.fold}_s0": "PanRM-BiLSTM, hierarchical head (E12)", f"splicebert_all_pair_f{a.fold}_s0": "SpliceBERT frozen + PanRM head (E10)", f"hyenadna_all_pair_f{a.fold}_s0": "HyenaDNA frozen + PanRM head (E10)", f"dnabert2_all_pair_f{a.fold}_s0": "DNABERT-2 frozen + PanRM head (E10)", f"ntv3_all_pair_f{a.fold}_s0": "NTv3 frozen + PanRM head (E10)", f"multirm_f{a.fold}": "MultiRM (E7)", f"transrnam_f{a.fold}": "TransRNAm (E7)", f"kmer_lr_f{a.fold}": "k-mer LR (E3)", f"ctx_lr_f{a.fold}": "+-2 context LR (E3)"}

frames = []
for f in sorted(R.glob(f"E*/*/results.csv")):
    run = f.parent.name
    if run not in LABEL:
        continue
    r = pd.read_csv(f)
    r = r[r.get("head_from", r.dataset) == r.dataset] if "head_from" in r else r
    frames.append(r.assign(run=run, name=LABEL[run]))
df = pd.concat(frames)
piv = {m: df.pivot_table(index="dataset", columns="name", values=m) for m in ("test_auroc", "test_auprc", "test_mcc", "testctx_auroc")}
ref = LABEL[REF]
rows = []
for name in piv["test_auroc"].columns:
    x = piv["test_auroc"][name]
    row = dict(model=name, datasets=int(x.notna().sum()), **{m: round(piv[m][name].mean(), 4) for m in piv})
    if name != ref:
        both = piv["test_auroc"][[ref, name]].dropna()
        row["PanRM_wins"] = f"{int((both[ref] > both[name]).sum())}/{len(both)}"
        row["wilcoxon_p"] = float(wilcoxon(both[ref], both[name]).pvalue) if len(both) > 5 else np.nan
    rows.append(row)
out = pd.DataFrame(rows).sort_values("test_auroc", ascending=False)
out.to_csv(R / f"comparison_f{a.fold}.csv", index=False)
piv["test_auroc"].round(4).to_csv(R / f"comparison_per_dataset_f{a.fold}.csv")
pd.set_option("display.width", 200)
print(out.to_string(index=False))

xs = [pd.read_csv(f) for f in R.glob(f"E6/*_f{a.fold}_s0/results.csv")]
if xs:
    xs = pd.concat(xs)
    xs = xs[xs.head_from != xs.dataset]
    e1 = piv["test_auroc"][ref]
    xs = xs.assign(in_species_auroc=xs.dataset.map(e1))
    xs[["model", "dataset", "head_from", "test_auroc", "in_species_auroc", "test_auprc", "testctx_auroc", "test_pos"]].to_csv(R / f"cross_species_f{a.fold}.csv", index=False)
    print("\n== held-out species (E6): scored with the same-modification head of another species\n",
          xs[["dataset", "head_from", "test_auroc", "in_species_auroc", "test_pos"]].round(3).to_string(index=False))
