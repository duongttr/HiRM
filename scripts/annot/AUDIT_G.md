# `RNA_MOD_MODEL_DESIGN_SPEC.md` Part G — the audit, answered

The spec asks for file paths and line numbers. Paths are relative to `/CBBL/home/duongtt/`; `panrm/` is
`rm_project/panrm/`, `rnadata/` is `Projects/OmniRM/rnadata/`, `SubRNAMod/` is `Projects/SubRNAMod/`.

## G.1 Dataset construction

| question | answer |
|---|---|
| How is a negative generated? | 5 per positive, in three slots — 2 `hard`, 2 `transcript`, 1 `global`. Rules: `rnadata/NGUYEN_TAC_TAO_NEGATIVE.md`; as run: `rnadata/HANDOFF.md` §"Giai đoạn 4". Same assembly, same strand, same centre base, same window treatment; local pool = the exons of the transcripts containing the positive (introns of the same gene for an intronic positive, ±5 kb for one outside any transcript). Every position within ±50 nt of **any** same-label positive in all six databases is excluded, as are the peak/region files that were not used as sites. |
| Same sample as the positive? | There is no sample: a negative is a genomic position, and it carries its matched positive's identity only through `matchedPositive`. This is what makes the spec's Part C undefined here — see below. |
| Same transcript? | Measured, not assumed: `panrm/prep_h/annot/audit/negative_strategy.tsv` recomputes the representative transcript of every negative and of its matched positive. The share that agree is in `REPORT.md`; the sampler's own log says the global fallback took 9.3 % of `hard` slots overall and 60 % in rice (`rnadata/final_dataset/logs_negatives_*/strategy_counts.tsv`). |
| positive : negative | 1 : 5, fixed, by construction (`negatives_Combined_positive_1to5.parquet`); identical for every modification. |
| Label matrix: 2-state or 3-state? | Neither, and the spec's problem does not arise. This project does not fit one 16-output multi-label head; it fits **one binary task per (Assembly, modType) pair** — 88 of them (`SubRNAMod/02_build_subset.py:7`, one row per (pair, site)) with a four-level head (global + modification + species + dataset, `panrm/scripts/panrm_train.py` `HiRM2`). A `(species, modification)` with no assay is simply not a pair, so there is no cell to fill with a fabricated `0` and nothing to mask. The loss is a plain BCE plus a pairwise term (`panrm_train.py:1636`). |
| Are "no assay" cells filled with 0? | They do not exist. See above. |
| Are peak-level assays used as base-level negatives? | No: a negative is never taken from inside a peak of its own label, because the peak/region files are exclusion zones. The peak-level problem is on the **positive** side instead: MeRIP/m6A-seq positives are base calls inside peaks, and `rnadata/HANDOFF.md` records one case where this is visible — in rice, 53 % of ac4C sites have ≥ 80 % of the C's within ±20 nt also labelled, median spacing 4 nt. The user's decision was to keep it and record it; rice is wholly in train and TAIR10 ac4C outside train carries `evalExclude`. |

## G.2 Split

| question | answer |
|---|---|
| Random, or by homology / species? | Both of the spec's [BAT BUOC] splits exist. (1) `panrm/scripts/prepare.py:37-38` first blocks every site whose 1,001 nt windows could overlap (`BLOCK_GAP = 1001`) and assigns whole blocks; `panrm/scripts/homology_split.py` then merges blocks whose 41 nt cores differ by ≤ 8 mismatches into groups and assigns groups whole, refusing a merge that would put more than 10 % of a pair's positives in one group (`homology_split.py:41,126,144`). (2) leave-one-species-out is `panrm_train.py --holdout_species`. |
| Was ortholog leakage checked? | Yes, and the published site-by-site split failed it: 89 % of its test positives had a training positive of the same pair within 500 nt (`prepare.py` docstring). That is why `prep_h` exists. After re-splitting, `prep_h/prepare_report.json` carries the same statistic, and `prep_h/homology_report.json` the group structure. |
| MMseqs2 clustering if random | Not needed; the core-mismatch grouping above does the same job on the 41 nt core and is what the figures use (`conserved` column of `prep_h/meta.parquet`). |

## G.3 Metadata

| question | answer |
|---|---|
| Is `technology` kept per site? | Yes, recoverable: `panrm/scripts/annot/extract_meta.py` pulls it from the JSON (`seqTypeList` for RMBase, `Technique`/`technique` for the atlases, the second token of their packed `GSE_tech_..._Coverage` string) into `prep_h/annot/meta/positives.parquet`. |
| GEO sample / cell line / tissue? | Yes for positives: `supportList` (GSE), `supportListSub` (GSM), `cellList`/`Cell_Line`/`Tissue`. Counts per pair in `prep_h/annot/audit/tech_by_pair.tsv`. |
| % of sites with sample attribution | In `prep_h/annot/audit/meta_overall.json`. |
| Is a site a union over studies? | Yes — the six databases were merged by position (`rnadata/HANDOFF.md` §"Giai đoạn 3"), and a site's `supportList` is the set of studies that called it. |

## G.4 Sequence

| question | answer |
|---|---|
| Window, site in the middle? | 1,001 nt, site at index 500 (`prepare.py:37,74`), cut from the stored 50,001 nt window at `SEQ_START = (50001 - 1001) // 2` (`SubRNAMod/02_build_subset.py:57`), which `02_build_subset.py` asserts for every row. |
| Is the minus strand reverse-complemented? | Yes, upstream, when the 50,001 nt windows were cut (`rnadata/HANDOFF.md` §"Quy ước cửa sổ"), and the negative sampler cuts its windows the same way. |
| genomic or spliced coordinates? | **Genomic.** This is the spec's §B.4 and the one recommendation of it that is not addressed here: a second, spliced branch would mean re-cutting 18.8 M windows along mature transcripts. What is addressed is the part that makes the difference measurable — the signed, direction-split distance to the nearest junction is in the feature block. |
| Are `N`s handled? | Yes: anything that is not ACGT/U becomes token 4, and token 4 is the embedding's `padding_idx` (`prepare.py:43-46`, `HiRM2.tok`). |
| Does the centre base match the modification? | Yes, for all 865,899 called sites of the 88 pairs; checked while building figure 7's cross-modification panel. |

## G.5 Features

| question | answer |
|---|---|
| GFF/GFF3 for all 27 assemblies? | Yes. All 27 assemblies of the 88 pairs have one (`rnadata/assemblies/<assembly>/annotation/`), 71 files with pinned SHA-256 in `rnadata/final_dataset/logs_negatives_*/annotation.tsv`. What is missing is not a whole assembly but individual sequences: **6,985 rows, 0.0371 %**, sit on a contig or scaffold its GFF does not mention, concentrated in rice (4,998 of 405,930 IRGSP-1.0 rows, 1.2 %) and otherwise in the hundreds or fewer (hg38 711, BDGP6 667, rheMac8 131, …). Those rows carry `annot_none = 1`. AFGM01, the one assembly with no annotation file, carries no pair of the 88. |
| Are any annotation features computed? | They were not. They are now: `panrm/scripts/annot/`, 41 columns, documented in `README.md` of that folder. |
| Which transcript when several cover a site? | MANE Select → Ensembl canonical / RefSeq Select → longest CDS → longest transcript, resolved into a non-overlapping segmentation (`gffcache.py`, "representative transcript"). The spec's §B.5 ambiguity statistics are features in their own right: `log_n_tx_covering`, `region_entropy`, `is_constitutive_exon`. |
| Is missing filled with 0? | No. Zeros **plus** `annot_none = 1`, which is one learned offset in the branch's first layer, and the same encoding `--annot_group_dropout` writes (spec B.6 (2)(3)). |

## G.7 The current model

| question | answer |
|---|---|
| Architecture | `HiRM2` in `panrm/scripts/panrm_train.py`: conv front end (kernels 3,7,11,21) → 2 bidirectional diagonal-S4D blocks (hidden 192, state 32) → readout (centre, mean) → 256-d embedding → a four-level additive head (global + modification + species + dataset), 682,644 parameters, 691,636 with the annotation branch. 88 binary tasks through one shared trunk, not 16 independent models. |
| Loss, imbalance | BCE on 1:1 context-matched pairs (`make_pairs`), plus `pair_weight * softplus(logit_neg - logit_pos)`. No OHEM and no uncertainty weighting: the 1:1 pairing and the temperature sampling (`--sampling temp --alpha 0.64 --max_repeat 2.0`) do that work, and each was chosen by the HPO blocks. |
| Metrics | AUPRC (primary), AUROC, MCC, F1, sensitivity, specificity — per pair, on the frozen test part, plus a context-matched variant (`testctx_*`). Macro AUPRC over the 88 pairs is the headline. "Within-sample AUC" (spec E.2) does not apply: a negative belongs to no sample. |

## What the spec asks for that this dataset cannot carry

* **Part C, the enzyme / context vector.** Not dropped for lack of data but because it is undefined on the
  negative side, and the spec's own algebra (§C.5) says what follows. A negative has no sample; the only
  vector it could be given is its matched positive's, and then the vector is **constant within every matched
  group**, so `score_i − score_j` inside a pair cannot depend on it. §C.6's Test 1 would have to come out at
  zero by construction, and a non-zero result would be a bug, not a finding. On top of that only
  one third of positives name a single GEO sample at all, against §C.8's ~30 % threshold.
* **§A.4, the Dawid–Skene annotator layer, and §A.5's technology embedding.** Both need the technology of
  each observation. Positives have it; negatives cannot. A technology input would therefore be a label in
  disguise, and `Se_t`/`Sp_t` cannot be identified from a class that has no `t`. Technology is used the other
  way instead, which the spec also asks for and which is new here: as a reporting stratum (E.2) and as a
  held-out assay (A.6 Test A). `tech_by_pair.tsv` says which pairs can carry that test.
* **§B.4's spliced branch.** Feasible, not cheap: re-cutting every window along its mature transcript. Left
  as the one open item, with the junction-distance features standing in for the part of it that is a feature.
