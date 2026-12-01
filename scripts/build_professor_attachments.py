"""Attachments for the professor's questions (2026-11-16), one folder per question, in manuscript/attachments/.

Everything here is copied or derived from files on disk, so the folder can be rebuilt at any time:
    /CBBL/home/duongtt/rm_project/venvs/panrm/bin/python scripts/build_professor_attachments.py
manuscript/ is synced to OneDrive, so the folder appears there within two minutes.
"""
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figs"))
import common  # noqa: E402
import style  # noqa: E402

OUT = ROOT / "manuscript/attachments"
OUT.mkdir(parents=True, exist_ok=True)


def d(name):
    p = OUT / name
    p.mkdir(exist_ok=True)
    return p


def readme(folder, text):
    (folder / "README.txt").write_text(text.strip() + "\n")


meta_cols = ["row", "ds", "Assembly", "modType", "label", "Chrom", "Pos", "Strand", "part", "group", "block"]
meta = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=meta_cols)
# kept categorical: the interactive session has an 8 GB memory limit and 18.8 M Python strings would exceed it
meta["partition"] = pd.Categorical(np.where(meta.part == -1, "test", np.where(meta.part == 2, "validation", "training")))

# ---- Q01 site-level positives ---------------------------------------------------------------------------------
q = d("Q01_site_level_positives")
src = ROOT / "release/site_level_positives.tsv.gz"
if src.exists():
    shutil.move(str(src), q / src.name)
readme(q, """
site_level_positives.tsv.gz -- one row per positive (3,136,905), tab-separated, gzip.
Columns: pair, species, assembly, chrom, pos_1based, strand, modification,
databases_for_this_modification (records credited per modification), assays_at_position, geo_series_at_position,
pmid_at_position (these three are recorded per genomic position, so for the 0.5% of positions reported for two
modifications they can include the other modification's study), m6A_resolution (single-nucleotide assay /
peak only (position from motif) / other), homology_group, partition.
Too large for Excel (row limit 1,048,576): open with R, Python or a text editor, or filter by pair first.
""")

# ---- Q02 three traced examples ----------------------------------------------------------------------------------
q = d("Q02_merge_examples")
import pyarrow.compute as pc  # noqa: E402
import pyarrow.dataset as pds  # noqa: E402
comb = pds.dataset("/CBBL/home/duongtt/Projects/OmniRM/rnadata/final_dataset/Combined_positive_50001nt.parquet")
recs = []
for chrom, pos in [("NC_000001.11", 1014332), ("NC_000001.11", 44777717), ("NC_000001.11", 1316822)]:
    t = comb.to_table(columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "Source", "AdditionalMetadata"],
                      filter=(pc.field("Assembly") == "hg38") & (pc.field("Chrom") == chrom)
                      & (pc.field("Pos") == pos)).to_pandas()
    for r in t.itertuples():
        for x in json.loads(r.AdditionalMetadata):
            md = x.get("metadata", {})
            recs.append({"hg38_position": f"{r.Chrom}:{r.Pos} ({r.Strand})", "position_labels": r.modType,
                         "record_database": x.get("Database"), "record_modification": x.get("modType"),
                         "record_assembly": x.get("Assembly"), "record_chrom": x.get("Chrom"), "record_pos": x.get("Pos"),
                         "assay": md.get("seqTypeList") or md.get("technique"), "GEO": md.get("supportList"),
                         "cells": md.get("cellList"), "source_file": md.get("sourceFile"),
                         "liftover": json.dumps(x.get("liftover")) if x.get("liftover") else ""})
pd.DataFrame(recs).to_csv(q / "merge_examples_source_records.csv", index=False)
shutil.copy(ROOT / "figs/data/pair_sources.tsv", q / "databases_credited_per_pair.tsv")
shutil.copy(ROOT / "scripts/pair_sources.py", q / "pair_sources.py")
readme(q, """
merge_examples_source_records.csv -- every source record at the three human positions traced in the response
(one row per database record, with the record's own modification, assay, GEO series and original coordinate).
databases_credited_per_pair.tsv -- positives credited to each database per pair, counting only records of the
pair's own modification (the corrected Table S3 attribution). pair_sources.py -- the script that computes it.
""")

# ---- Q03 negatives ---------------------------------------------------------------------------------------------
q = d("Q03_negatives")
c = meta.groupby(["ds", "partition", "label"], observed=True).size().unstack("label", fill_value=0).rename(columns={0: "negatives", 1: "positives"})
c["negatives_per_positive"] = (c.negatives / c.positives.replace(0, np.nan)).round(3)
c.reset_index().rename(columns={"ds": "pair"}).to_csv(q / "counts_by_pair_and_partition.csv", index=False)
neg = pd.read_parquet(ROOT / "prep_h/annot/meta/negatives.parquet", columns=["Assembly", "modType", "negStrategy"])
neg["pair"] = neg.Assembly.astype(str) + "__" + neg.modType.astype(str).replace({"A-I": "I"})
neg = neg[neg.pair.isin(set(meta.ds.astype(str).unique()))]
pd.crosstab(neg.pair, neg.negStrategy).to_csv(q / "negative_strategy_by_pair.csv")
readme(q, """
counts_by_pair_and_partition.csv -- final positives and negatives per pair and partition (training, validation,
independent test) and their ratio.
negative_strategy_by_pair.csv -- how each pair's negatives were drawn: hard:kmer5 (same 5-mer), hard:kmer3 (same
3-mer, fallback), hard:local_base (same base, same transcript, fallback), hard:global_region (genome-wide, fallback),
transcript:local_base / transcript:global_region (same-transcript slot and its fallback), global:* (genome-wide slot).
""")

# ---- Q04 / Q05 homology ----------------------------------------------------------------------------------------
q = d("Q05_split_and_deduplication")
split = meta[["row", "ds", "Assembly", "modType", "Chrom", "Pos", "Strand", "label", "partition", "group", "block"]].rename(
    columns={"ds": "pair", "Pos": "pos_1based"})
split.to_parquet(q / "split_assignments.parquet", index=False, compression="zstd")
res = pd.read_csv(ROOT / "runs_h/P/final/hirm2_all_pair_final_f2_s0/results.csv")
res = res[res.head_from == res.dataset]
dd = res[["dataset", "train_pairs", "train_pairs_dropped", "train_pairs_dropped_self", "test_leak_pct", "test_leak_neg_pct"]].copy()
# results.csv `train_pairs` is len(D[d]["pos_rows"]) -- the pairs BUILT, before the deduplication mask is applied
# (panrm_train.py line ~1859; build_train() then subsets them by KEEP). Until 2026-12-01 this file called that
# column "after_dedup" and invented a "before" of built+dropped, which overstated the training set by 220,188.
dd["training_pairs_used"] = dd.train_pairs - dd.train_pairs_dropped
dd = dd.rename(columns={"dataset": "pair", "train_pairs": "training_pairs_built",
                        "train_pairs_dropped": "dropped_by_deduplication",
                        "train_pairs_dropped_self": "dropped_only_by_within_pair_rule",
                        "test_leak_pct": "pct_test_positives_with_other_pair_training_homolog_before_dedup",
                        "test_leak_neg_pct": "pct_test_positives_with_other_pair_training_negative_within_8mm"})
dd.to_csv(q / "deduplication_before_after_by_pair.csv", index=False)
bc = pd.read_csv(ROOT / "runs_h/sensitivity_f2/bin_counts.csv")
bc[bc.split == "homology"].to_csv(q / "test_positives_by_distance_bin.csv", index=False)
pd.DataFrame([
    # sample-based checks of 2026-11-16 (up to 3,000 test positives per modification), see the response, question 5
    dict(modification=m, cross_modification_core_le8=a, same_position_other_mod_in_training=b)
    for m, a, b in [("Am", .090, .014), ("Cm", .195, .003), ("D", .005, 0), ("Gm", .007, 0), ("I", .258, 0),
                    ("Um", .084, .025), ("Y", .045, .010), ("ac4C", .027, .001), ("m1A", .084, .059), ("m1G", 0, 0),
                    ("m2,2G", .098, 0), ("m2G", .024, 0), ("m5C", .221, 0), ("m5U", 0, 0), ("m6A", .018, .001),
                    ("m7G", .016, 0)]]).to_csv(q / "residual_overlap_sample.csv", index=False)
for s in ["homology_split.py", "panrm_train.py", "sensitivity.py"]:
    shutil.copy(ROOT / "scripts" / s, q / s)
shutil.copy(ROOT / "prep_h/homology_report.json", q / "homology_report.json")
readme(q, """
split_assignments.parquet -- every one of the 18,819,572 windows: pair, coordinate (1-based), label, partition,
homology group and block (Parquet; open with pandas.read_parquet or R arrow::read_parquet).
deduplication_before_after_by_pair.csv -- training pairs of each pair before and after deduplication in the final
HiRM-S run, how many were removed only by the within-pair rule, and the pre-dedup share of test positives with a
training homolog in another pair (the corrected Table S11 flag).
test_positives_by_distance_bin.csv -- test positives per pair by mismatches to the nearest training-partition
positive before deduplication (Table S14), with min/median/max distance.
residual_overlap_sample.csv -- the sample-based checks of question 5.
homology_split.py (grouping and partition), panrm_train.py (deduplication: function dedup()), sensitivity.py
(distance bins); homology_report.json (merges, refused merges, group counts).
""")
q4 = d("Q04_human_m6A_walkthrough")
n = pd.read_parquet(ROOT / "runs_h/sensitivity_f2/nearest_homology.parquet")
n = n[n.ds.astype(str) == "hg38__m6A"]
import torch  # noqa: E402
hc = torch.load(ROOT / "runs_h/P/holdout/dedup_hirm2_all_pair_holdout-hg38_holdout-hg38_f2_88ds.pt",
                weights_only=False)["homolog"]["hg38__m6A"]
cons = meta[(meta.ds == "hg38__m6A") & (meta.label == 1) & (meta.part == -1)]
cons_flag = pd.read_parquet(ROOT / "prep_h/meta.parquet", columns=["row", "conserved"]).set_index("row").conserved
pd.DataFrame([
    ("test positives", len(n)),
    ("Table S14: nearest training/validation positive of m6A, any species, <=8 mismatches (pre-dedup)", int((n.mm_any <= 8).sum())),
    ("  of which the nearest such positive is in human itself", int((n.mm_same <= 8).sum())),
    ("Corrected S11 flag: training positive of ANOTHER pair within 8 mismatches (pre-dedup)", int(hc.homolog_other.sum())),
    ("Corrected S11 clean positives", int(len(hc) - hc.homolog_other.sum())),
    ("Old S11 flag (group contains another species, `conserved`)", int(cons_flag.reindex(cons.row).sum())),
    ("Old S11 clean positives", int(len(cons) - cons_flag.reindex(cons.row).sum())),
    ("test negatives (kept in both sets)", int(((meta.ds == "hg38__m6A") & (meta.label == 0) & (meta.part == -1)).sum())),
], columns=["quantity", "count"]).to_csv(q4 / "hg38_m6A_counts.csv", index=False)
readme(q4, "hg38_m6A_counts.csv -- every count of the walk-through in question 4, recomputed from the stores.")

# ---- Q06-Q08 leave-one-species-out -----------------------------------------------------------------------------
q = d("Q06-08_leave_one_species_out")
z = common.zeroshot()
z.reset_index().to_csv(q / "loso_per_pair_all_metrics.csv", index=False)
rows = []
for w in ("all", "clean"):
    ok = z.dropna(subset=[f"zs_auprc_{w}", f"pp_auprc_{w}"])
    for p, r in ok.iterrows():
        rows.append(dict(positives=w, pair=p, species=style.SPECIES_NAME.get(r.assembly, r.assembly), modification=r["mod"],
                         zero_shot=r[f"zs_auprc_{w}"], per_pair=r[f"pp_auprc_{w}"], in_training=r[f"in_auprc_{w}"],
                         zero_shot_minus_per_pair=r[f"zs_auprc_{w}"] - r[f"pp_auprc_{w}"],
                         single_species_modification=r["mod"] in ("m7G", "m1G", "m5U")))
pdiff = pd.DataFrame(rows)
pdiff.to_csv(q / "paired_differences_zero_shot_vs_per_pair.csv", index=False)
summ = []
rng = np.random.default_rng(0)
for w, g in pdiff.groupby("positives"):
    g = g[g.pair.isin(z.dropna(subset=["zs_auprc_clean", "pp_auprc_clean"]).index)] if w == "clean" else g
    sp = g.species.unique()
    bs = [g.set_index("species").loc[rng.choice(sp, len(sp))].zero_shot_minus_per_pair.mean() for _ in range(10000)]
    from scipy.stats import wilcoxon
    summ.append(dict(positives=w, pairs=len(g), mean=g.zero_shot_minus_per_pair.mean(), median=g.zero_shot_minus_per_pair.median(),
                     higher=int((g.zero_shot_minus_per_pair > 0).sum()), lower=int((g.zero_shot_minus_per_pair < 0).sum()),
                     wilcoxon_p=wilcoxon(g.zero_shot_minus_per_pair).pvalue,
                     ci95_low_species_bootstrap=np.percentile(bs, 2.5), ci95_high_species_bootstrap=np.percentile(bs, 97.5)))
pd.DataFrame(summ).to_csv(q / "paired_differences_summary.csv", index=False)
shutil.copy(ROOT / "scripts/zeroshot.py", q / "zeroshot.py")
readme(q, """
loso_per_pair_all_metrics.csv -- every pair: zero-shot (zs_), mean in-training over the 26 other runs (in_), its sd
(sd_) and the per-pair model (pp_), for AUROC, AUPRC, MCC, F1, sensitivity, specificity; _all = all test positives,
_clean = positives without a pre-dedup training homolog in another pair. Held-out thresholds are label-free.
paired_differences_zero_shot_vs_per_pair.csv -- the per-pair differences behind question 8 (m7G, m1G and m5U flagged).
paired_differences_summary.csv -- mean, median, counts, Wilcoxon P and the 95% CI with species resampled (10,000 draws).
zeroshot.py -- the scoring script.
""")

# ---- Q09 configurations and logs --------------------------------------------------------------------------------
q = d("Q09_configs_and_training_logs")
runs = sorted((ROOT / "runs_h/P/baselines").glob("*_pair_f2_s0")) + [ROOT / "runs_h/P/final/hirm2_all_pair_final_f2_s0",
                                                                    ROOT / "runs_h/P/annot/hirm2_all_pair_annot_f2_s0",
                                                                    ROOT / "runs_h/P/ablation/hirm2_none_pair_f2_s0"]
for r in runs:
    t = q / r.name
    t.mkdir(exist_ok=True)
    for f in ("config.json", "history.csv", "results.csv"):
        if (r / f).exists():
            shutil.copy(r / f, t / f)
shutil.copy(ROOT / "scripts/fm_models.py", q / "fm_models.py")
shutil.copy(ROOT / "scripts/rnafm_extract.py", q / "fm_feature_extraction.py")
readme(q, """
One folder per run: config.json (every setting, including learning rate, encoder learning rate, window, batch,
epochs/patience, seed), history.csv (per epoch: training loss and macro validation AUPRC; for per-pair runs, one
block per pair), results.csv (per-pair validation and test metrics). *_all_pair_* = one shared model, *_none_pair_*
= one model per pair. hirm2_all_pair_final = HiRM-S, hirm2_all_pair_annot = HiRM-ST.
fm_models.py / fm_feature_extraction.py -- how the five frozen language models were tokenised, pooled and extracted.
""")

# ---- Q11 low-data gain ------------------------------------------------------------------------------------------
q = d("Q11_low_data_gain")
xl = ROOT / "manuscript/HiRM_supplementary_tables.xlsx"
s3 = pd.read_excel(xl, "Table S3").set_index("Pair")
s9 = pd.read_excel(xl, "Table S9")
h = s9[s9.Method == "HiRM-S"].pivot_table(index="Pair", columns="Regime", values="AUPRC")
h["gain"] = h["shared"] - h["per-pair"]
g = s3[["Species", "Modification", "Main evidence"]].join(h, how="inner").dropna(subset=["gain"])
g["positives"] = s3[["training positives", "validation positives", "test positives"]].sum(axis=1).reindex(g.index)
cols = json.load(open(ROOT / "prep_h/annot/cols.json"))
names = cols["names"] if isinstance(cols, dict) else cols
F = np.load(ROOT / "prep_h/annot/feats.npy", mmap_mode="r")
pos = meta[meta.label == 1].sort_values("row")
idx = [names.index("biotype_tRNA"), names.index("biotype_rRNA")]
trr = pd.Series((np.asarray(F[pos.row.values][:, idx]) > 0.5).any(1), index=pos.ds.astype(str).values).groupby(level=0).mean()
g["annotated_tRNA_rRNA_share"] = trr.reindex(g.index)
g.rename(columns={"per-pair": "AUPRC_per_pair", "shared": "AUPRC_shared"}).to_csv(q / "gain_by_pair.csv")
readme(q, """
gain_by_pair.csv -- per pair: species, modification, main evidence (Table S3), positives, HiRM-S AUPRC per pair and
shared (Table S9), the gain, and the share of positives annotated as tRNA or rRNA by the genome annotation (incomplete
for mammalian rRNA).
""")

# ---- Q12-Q13 external ---------------------------------------------------------------------------------------------
q = d("Q12-13_external_validation")
for f in ["runs_h/variants/zeroshot_mammals/build_report.csv", "runs_h/variants/zeroshot_mammals/genomic_report.csv",
          "runs_h/variants/zeroshot_mammals/genomic_per_species.csv", "runs_h/variants/zeroshot_mammals/far_nohomolog.csv",
          "runs_h/variants/zeroshot_fungal_editing/build_report.csv", "runs_h/variants/zeroshot_fungal_editing/per_species_S_ST.csv",
          "runs_h/variants/zeroshot_fungal_editing/heads_comparison.csv", "runs_h/variants/zeroshot_fungal_editing/heads_comparison_ST.csv"]:
    p = ROOT / f
    shutil.copy(p, q / (p.parent.name.replace("zeroshot_", "") + "__" + p.name))
readme(q, """
mammals__build_report.csv -- per atlas species: sites, share of transcripts found, share of 5-mers matching the
Ensembl release, sites kept. mammals__genomic_report.csv -- lift to the genome: mapped, centre base A, genomic 5-mer
= transcript 5-mer. mammals__genomic_per_species.csv -- positives, negatives and AUROC/AUPRC by stratum (all / far from
junctions / near). mammals__far_nohomolog.csv -- similarity of atlas sites to training m6A positives and AUROC on the
sites without a training homolog. fungal_editing__build_report.csv -- curated sites and genome-base check per fungus;
fungal_editing__per_species_S_ST.csv -- zero-shot and N. crassa-head AUROC; fungal_editing__heads_comparison*.csv --
every A-to-I head.
""")

# ---- Q15 m6A by resolution -----------------------------------------------------------------------------------------
q = d("Q15_m6A_by_resolution")
SNT = {"miCLIP", "miCLIP2", "m6A-CLIP-seq", "m6A-CLIP", "m6A-CLIP/IP", "meCLIP", "MAZTER-seq", "DART-seq", "m6A-SAC-seq",
       "m6A-REF-seq", "m6ACE", "m6A-label-seq"}
X = np.load(ROOT / "prep_h/seq_1001.npy", mmap_mode="r")
out = []
for asm in ("hg38", "mm10"):
    pr = f"{asm}__m6A"
    s = pd.read_parquet(ROOT / "prep_h/annot/meta/positives.parquet", columns=["Assembly", "Chrom", "Pos", "Strand", "modType", "tech"],
                        filters=[("Assembly", "==", asm)])
    s = s[s.modType.astype(str).str.split(";").apply(lambda l: "m6A" in l)].copy()
    for c in ["Chrom", "Strand"]:
        s[c] = s[c].astype(str)
    s["snt"] = s.tech.astype(str).str.split(r"[;,]").apply(lambda l: bool({x.strip() for x in l} & SNT))
    m = meta[(meta.ds == pr) & (meta.part == -1)][["row", "Chrom", "Pos", "Strand", "label"]].copy()
    for c in ["Chrom", "Strand"]:
        m[c] = m[c].astype(str)
    m = m.merge(s[["Chrom", "Pos", "Strand", "snt"]].drop_duplicates(["Chrom", "Pos", "Strand"]), on=["Chrom", "Pos", "Strand"], how="left")
    m = m.merge(pd.read_parquet(ROOT / f"runs_h/P/final/hirm2_all_pair_final_f2_s0/pred_{pr}.parquet", columns=["row", "prob"]), on="row").sort_values("row")
    k = np.asarray(X[m.row.values, 498:503])
    m["kmer"] = ["".join("ACGTN"[i] for i in r) for r in k]
    m["drach"] = m.kmer.str.fullmatch("[AGT][AG]AC[ACT]")
    negs = m[m.label == 0]

    def strat(p):
        a, wts = [], []
        for _, gg in pd.concat([p, negs]).groupby("kmer"):
            if gg.label.nunique() == 2:
                a.append(roc_auc_score(gg.label, gg.prob)); wts.append(gg.label.sum())
        return np.average(a, weights=wts)
    for nm, p in [("single-nucleotide assay", m[(m.label == 1) & (m.snt == True)]),
                  ("peak only (position from motif)", m[(m.label == 1) & (m.snt == False)]),
                  ("single-nucleotide, DRACH", m[(m.label == 1) & (m.snt == True) & m.drach]),
                  ("single-nucleotide, not DRACH", m[(m.label == 1) & (m.snt == True) & ~m.drach])]:
        x = pd.concat([p, negs])
        wt = np.where(x.label == 1, 1.0, 5 * len(p) / len(negs))
        out.append(dict(pair=pr, positives=nm, n_positives=len(p), n_negatives=len(negs), auroc=roc_auc_score(x.label, x.prob),
                        auprc_at_5_negatives_per_positive=average_precision_score(x.label, x.prob, sample_weight=wt),
                        auroc_within_5mer=strat(p)))
pd.DataFrame(out).to_csv(q / "hirm_s_m6A_by_resolution.csv", index=False)
readme(q, """
hirm_s_m6A_by_resolution.csv -- HiRM-S on the human and mouse m6A test sets, positives split by the resolution of
their evidence (all test negatives each time): AUROC, AUPRC (prevalence-adjusted to 5 negatives per positive) and
AUROC within 5-mer.

The ISM files below are NOT rebuilt by this script; they come from
  scripts/ism_resolution_groups.py   (which test positives are single-nucleotide / peak-only / without DRACH)
  runs_h/P/ism_resolution/run.sh     (panrm_train.py --ism --ism_groups on the final HiRM-S model, read-only)
  scripts/ism_resolution_analysis.py (the files here)
Same rule as the published logo (Fig. 5b): the first 400 called test positives of each group, +-25 nt, effect =
logit(original) - mean logit(the three single-base mutants); the centre A is never mutated.
ism_logos_by_resolution.png/.pdf    logos (+-5 nt), human and mouse x all / single-nt / peak-only / single-nt w/o DRACH
ism_drach_effects_by_resolution.csv mean effect of each base at -2..+2, 95% site-bootstrap CI, sites carrying the base
ism_profile_by_resolution.csv       per-position mean effect and mean |effect|, +-25 nt
ism_logo_similarity.csv             Pearson r between logo matrices (+-5 and +-25 nt), with split-half references
ism_reproduces_published.csv        the recomputed "all" group against the published Fig. 5b sweep
""")

# ---- Q16 release ----------------------------------------------------------------------------------------------------
q = d("Q16_release")
for f in (ROOT / "release").iterdir():
    shutil.copy(f, q / f.name)
w = q / "weights"
w.mkdir(exist_ok=True)
for s_ in (0, 1, 2):
    shutil.copy(ROOT / f"runs_h/P/final/hirm2_all_pair_final_f2_s{s_}/model.pt", w / f"HiRM-S_seed{s_}.pt")
shutil.copy(ROOT / "runs_h/P/annot/hirm2_all_pair_annot_f2_s0/model.pt", w / "HiRM-ST_seed0.pt")
pred = []
for f in sorted((ROOT / "runs_h/P/final/hirm2_all_pair_final_f2_s0").glob("pred_*.parquet")):
    pr = f.stem[len("pred_"):]
    if "_x" in pr and pr.split("_x")[-1].count("__"):
        continue
    pred.append(pd.read_parquet(f, columns=["row", "label", "prob"]).assign(pair=pr))
pd.concat(pred).to_parquet(q / "HiRM-S_seed0_test_predictions.parquet", index=False, compression="zstd")
with zipfile.ZipFile(q / "code_snapshot_2026-11-16.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for pat in ("scripts/*.py", "scripts/*.sh", "scripts/*.sbatch", "scripts/annot/*.py", "figs/*.py", "figs/panels/*.py",
                "figs/drawio/*.py", "manuscript/*.py"):
        for f in sorted(ROOT.glob(pat)):
            zf.write(f, f.relative_to(ROOT))
readme(q, """
RELEASE_MANIFEST.md -- what each result is built from, what can be released, what is still needed from the authors.
code_snapshot_2026-11-16.zip -- every script, figure module and manuscript builder (SHA-256 in code_sha256.txt).
weights/ -- HiRM-S (3 seeds) and HiRM-ST model.pt (PyTorch state dict + config).
HiRM-S_seed0_test_predictions.parquet -- per-site test probabilities of HiRM-S for all 88 pairs (row = index into
split_assignments.parquet of question 5).
requirements_panrm_freeze.txt, python_torch_cuda.txt -- the software environment. artefact_sha256.txt -- checksums.
""")
print("built", OUT)
for p in sorted(OUT.iterdir()):
    size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    print(f"  {p.name:40s} {size / 1e6:8.1f} MB")
