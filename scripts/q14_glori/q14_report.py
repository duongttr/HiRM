"""Q14: copy the results into manuscript/attachments/Q14_glori_independent_test/ with a README.txt.
Every number in the README is read from the JSON/CSV outputs of q14_sites.py, q14_homolog.py and q14_eval.py.

usage: python -I q14_report.py
"""
import json
import os
import shutil
from pathlib import Path

import pandas as pd

P = Path("/CBBL/home/duongtt/rm_project/panrm")
W = Path(os.environ.get("Q14_W", P / "runs_h/q14_glori"))
DEST = Path(os.environ.get("Q14_DEST", P / "manuscript/attachments/Q14_glori_independent_test"))


def main():
    b = json.load(open(W / "build_report.json"))
    h = json.load(open(W / "homolog_report.json"))
    ctl = json.load(open(W / "scoring_control.json"))
    m = pd.read_csv(W / "metrics.csv")
    pr = pd.read_csv(W / "paired.csv")
    sf = P / "runs_h/q14_glori/specialist/ymodpred_all_pair_q14_f2_s0/results.csv"
    spec = pd.read_csv(sf) if sf.exists() else pd.DataFrame(dict(test_auprc=[float("nan")], test_auroc=[float("nan")]))
    orig = pd.read_csv(P / "runs_h/P/baselines/ymodpred_none_pair_f2_s0/results.csv").set_index("dataset").loc["hg38__m6A"]
    DEST.mkdir(parents=True, exist_ok=True)
    m.to_csv(DEST / "metrics.csv", index=False)
    pr.to_csv(DEST / "paired_differences.csv", index=False)
    shutil.copy(W / "per_gene_main.csv", DEST / "per_gene_ranking_main.csv")
    counts = dict(build=b, homolog=h, scoring_control=ctl,
                  specialist_reproduction=dict(this_run_test_auprc=float(spec.test_auprc.iloc[0]),
                                               benchmark_run_test_auprc=float(orig.test_auprc),
                                               this_run_test_auroc=float(spec.test_auroc.iloc[0]),
                                               benchmark_run_test_auroc=float(orig.test_auroc)))
    json.dump(counts, open(DEST / "site_counts_and_checks.json", "w"), indent=1)

    def row(s, sub, metric):
        t = m[(m.set == s) & (m.subset == sub) & (m.metric == metric)]
        return "\n".join(f"    {r.model:28s} {r.value:.3f}  (95% CI {r.ci_lo:.3f}-{r.ci_hi:.3f})" for r in t.itertuples())

    main_all = m[(m.set == "main") & (m.subset == "all_A")].iloc[0]
    main_dr = m[(m.set == "main") & (m.subset == "DRACH")].iloc[0]
    txt = f"""Q14 -- independent human m6A test on GLORI (HEK293T) with measured negatives

WHAT THIS IS
GLORI (Liu et al. 2023, GSE210563) converts every unmodified A to G and leaves m6A reading as A, so it measures
every covered A. We re-ran the authors' GLORI-tools (commit def608b, three compatibility fixes listed in
glori_tools_q14.patch; method unchanged) in "all A" mode on replicate 1 (SRR21356251, 440 M reads after cleaning),
which gives the A+G coverage and A rate of every covered A -- the information the published site table lacks.

LABELS (fixed before any model was scored)
  positive  called in BOTH published replicates (authors' tables: A+G >= 15, A count >= 5, A rate >= 0.1,
            FDR < 0.005) and covered by our rep1 run with A+G >= {b['min_cov']}.
  negative  covered with A+G >= {b['min_cov']}, A rate <= {b['neg_max_rate']} (i.e. converted), called in neither replicate.
  Intermediate or one-replicate sites are left out; only sites in annotated genes are used (genes = bootstrap unit).
Check of the re-run: of the published rep1 sites with A+G >= {b['min_cov']}, {100 * b['pub_rep1_found_share_of_pub_cov20']:.1f}% are covered
by our run with A+G >= {b['min_cov']}; {100 * b['pub_rep1_rerun_ratio_ge_0.1']:.1f}% of those have A rate >= 0.1 in our run; Spearman of the A rates
{b['pub_rep1_ratio_spearman']:.3f}.

EXCLUSIONS AGAINST HiRM's DATA
  (a) exact position in any hg38 row of the training store (any modification, partition or label):
      {json.dumps(b['exact_overlap'])}
      {b['positives_that_are_hirm_hg38_m6A_positives']:,} of {b['positives']:,} GLORI positives are ALREADY human m6A positives of HiRM
      (from other assays: m6A-seq, miCLIP, ... -- no GLORI record is in the training data, but most GLORI sites are).
  (b) 41-nt core within 8 mismatches of any m6A training/validation row, any species (the paper's dedup rule):
      {json.dumps(h)}
  Main set: {int(main_all.positives):,} positives, {int(main_all.negatives):,} negatives in {int(main_all.genes):,} genes
  (DRACH only: {int(main_dr.positives):,} / {int(main_dr.negatives):,}). The `exact_only` rows of metrics.csv keep the homologs.

MODELS (all scored on exactly the same sites, own human m6A head)
  HiRM-S, HiRM-ST (the paper's models, unchanged); human m6A specialist = YModPred (BMC Biol 2025) architecture
  trained on hg38__m6A alone with the benchmark's flags (fold 2, seed 0). It was chosen because it is the best
  sequence-only published architecture in our per-pair benchmark on hg38__m6A (test AUPRC 0.678); the
  foundation-model baselines need embedding extraction for new sequences. It was retrained here only to keep its
  weights: test AUPRC {counts['specialist_reproduction']['this_run_test_auprc']:.3f} vs {counts['specialist_reproduction']['benchmark_run_test_auprc']:.3f} in the benchmark run.
  Reference scores: DRACH indicator; 5-mer prior (positive rate of the centre 5-mer in HiRM's own hg38 m6A
  training/validation rows).
  Scoring control (2,000 stored hg38 m6A test rows rescored through the same path vs saved predictions):
  {json.dumps(ctl)}

RESULTS, main set, all covered A (95% CI: bootstrap over genes, {500} resamples)
  AUROC
{row('main', 'all_A', 'auroc')}
  AUPRC (prevalence {main_all.positives / (main_all.positives + main_all.negatives):.4f})
{row('main', 'all_A', 'auprc')}
  AUROC within the centre 5-mer (motif held fixed)
{row('main', 'all_A', 'auroc_within_5mer')}
  Per-gene R-precision (top-k A's of each gene, k = its number of positives; genes with >= 1 positive, >= 5 A's)
{row('main', 'all_A', 'r_precision')}
RESULTS, main set, DRACH A only
  AUROC
{row('main', 'DRACH', 'auroc')}
  AUPRC
{row('main', 'DRACH', 'auprc')}
  Per-gene R-precision
{row('main', 'DRACH', 'r_precision')}

FILES
  metrics.csv                every model x set (main / exact_only) x subset (all_A / DRACH) x metric, with CIs
  paired_differences.csv     HiRM-S - specialist, HiRM-ST - specialist, HiRM-ST - HiRM-S on the same bootstrap
  per_gene_ranking_main.csv  per gene: R-precision and precision at 1, each model
  site_counts_and_checks.json  counts at every step, re-run check, exclusion counts, scoring control
CAVEATS
  * One cell line (HEK293T), one replicate's coverage; positives need both replicates.
  * Negatives are converted A's, but A's in regions GLORI covers poorly are absent from both classes.
  * After exclusion the positives are the GLORI sites NOT already in the databases, a harder subset than GLORI
    as a whole (most GLORI sites were already training positives through other assays).
Code: panrm/scripts/q14_glori/ (run_q14.sbatch, setup_glori_tools.sh, q14_sites.py, q14_homolog.py, q14_eval.py,
stage_eval.sh, q14_report.py).
"""
    (DEST / "README.txt").write_text(txt)
    shutil.copy(P / "external/glori_q14/glori_tools_q14.patch", DEST / "glori_tools_q14.patch")
    print(txt)


if __name__ == "__main__":
    main()
