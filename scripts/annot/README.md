# Annotation features for HiRM — `RNA_MOD_MODEL_DESIGN_SPEC.md`, Part B

The sequence model is fixed (`scripts/final_args.txt`, 682,644 parameters, `test / fold_ens`, fold 2, seed 0).
This folder adds the spec's genome-annotation block to it as a second input branch, and — just as important —
establishes which of the spec's other recommendations this dataset can and cannot carry.

## The one rule

> A feature goes into the model only if it can be computed **identically for a positive and for a negative**
> from `(Assembly, Chrom, Pos, Strand)` plus the species' GFF.

RMBase and the five atlases record `Region`, `geneID`, `geneType`, `cellList`, `seqTypeList`, `supportList`,
`Score` — for their **positives only**. A negative has no such record. A feature read out of those fields would
therefore be present for one class and absent for the other, and the model would separate the two classes by
noticing which rows have a value. That is why none of them is an input here. The assay and the GEO series are
read out in `audit.py meta` instead, where they belong: as strata to report over and as technologies to hold
out (spec A.6 Test A, E.2).

## Where the data comes from

```
OmniRM/rnadata/final_dataset/Combined_positive_50001nt.parquet     3,147,057 positives, JSON per site
OmniRM/rnadata/final_dataset/negatives_..._1to5.parquet           15,733,427 negatives, 5 per positive
   |  SubRNAMod/02_build_subset.py   keeps the 88 (Assembly, modType) pairs with >= 100 sites per class,
   |                                 cuts 50,001 nt -> 1,001 nt, one row per (pair, site)
   v
panrm/prep_h/meta.parquet + seq_1001.npy    18,819,572 rows, re-split by homology block (scripts/prepare.py)
```

The subset dropped `AdditionalMetadata`, so the metadata is recovered by joining back on
`(Assembly, Chrom, Pos, Strand, modType)` with `A-I` folded into `I` — `extract_meta.py` does that join and
flattens the JSON into two tables. The annotation **features**, though, are not recovered from the metadata at
all: they are computed from the same 71 GFF3 files the negative sampler used (`logs_negatives_*/annotation.tsv`
pins each file's SHA-256), which is what makes them available for both classes.

All 27 assemblies of the 88 pairs have a GFF; 0.037 % of rows sit on a sequence the GFF does not mention and
are flagged `annot_none`.

## The 41 features

| group | columns | spec |
|---|---|---|
| `region` | one-hot CDS / 5UTR / 3UTR / ncRNA_exon / intron / antisense / intergenic | B.3 |
| `pos` | `rel_pos_tx`, `signed_log_dist_start`, `signed_log_dist_stop`, `log_dist_TSS`, `log_dist_polyA` | B.3 (3) |
| `exon` | `signed_log_dist_up_jx`, `signed_log_dist_down_jx` (split by direction, B.3 (1)), `log_exon_length`, `rel_pos_in_exon`, `is_first_exon`, `is_last_exon`, `is_single_exon`, `exon_rank_norm` | B.3 (2) |
| `tx` | `log_tx_length`, `log_n_exons`, biotype one-hot (8) | B.3 |
| `ambig` | `log_n_tx_covering`, `region_entropy`, `is_constitutive_exon`, `log_dist_jx_any` | B.5 |
| `seq` | `gc_41`, `gc_201`, `gc_1001` | B.3 tier 1 |
| `qual` | `annot_full`, `annot_gene_only`, `annot_none`, `has_rep_tx` | B.6 (1) |

Distances are measured along the **mature transcript** when the site is exonic (the spliced coordinate), and
fall back to the genomic distance when it is intronic. The representative transcript is MANE Select, then
Ensembl canonical / RefSeq Select, then the longest CDS, then the longest transcript; overlapping genes are
resolved by the same order into a non-overlapping segmentation, so every site has one description.

Two features the spec asks for are deliberately **absent**:

* `unpaired_prob` and the rest of the secondary-structure block. It is already measured in this project
  (`scripts/structure_probe.py`, figure 7): unpaired probability used directly as a score has median AUROC
  0.552 over 24 pairs, below 0.5 in 9 of them, and the trained model's own ISM shows it does not use pairing
  (paired − unpaired +0.042, Wilcoxon P = 0.76). Folding 18.8 M windows for a signal that was measured not to
  be there is not worth the CPU.
* `dist_junction_max` / `_mean` over all covering transcripts (B.5). The minimum is here (`log_dist_jx_any`);
  the max and the mean need the per-transcript set at each site, which is the one quantity a searchsorted count
  cannot give. `log_n_tx_covering` and `region_entropy` already say how ambiguous the site is.

## How missing is encoded

Not zero. A row with no annotation carries zeros in the five annotation groups **and** `annot_none = 1`, so the
first linear layer of the branch learns one offset for that state — the spec's "missing = learned embedding"
(B.6 (3)) without a second token to keep in step. `--annot_group_dropout 0.3` writes exactly that same
encoding for a random 30 % of training rows, which is B.6 (2): the model has to stay usable on sequence alone,
and in a 27-species dataset it often has to be.

## In the model

`--annot prep_h/annot` adds, inside `HiRM2`:

```
a (41 raw) -> standardise (buffers from norm.npz) -> Linear 64 -> GELU -> Dropout -> Linear 32 -> GELU
z (256, the sequence embedding)  ||  a (32)   ->  the four-level head scores the 288-d vector
```

Concatenation, not addition: every level of the head — global, modification, species, dataset — gets its own
weights over the annotation slots too, so "distance to the stop codon matters for m6A and not for Y" is
something the model can represent rather than something it has to average over 16 modifications. The cost is
**+8,992 parameters** (682,644 → 691,636, +1.3 %).

## Running it

```bash
python scripts/annot/gffcache.py <assembly>        # GFF3 -> prep_h/annot/cache/<assembly>.npz
python scripts/annot/annot_features.py <assembly>  # -> prep_h/annot/rows/<assembly>.npz
python scripts/annot/merge.py                      # -> prep_h/annot/{feats.npy,norm.npz,cols.json}
python scripts/annot/extract_meta.py               # -> prep_h/annot/meta/{positives,negatives}.parquet
python scripts/annot/audit.py {validate|regions|probe|strategy|meta}
sbatch scripts/annot_arms.sbatch                   # the +annot and annotation-only arms
python scripts/annot/matched_eval.py RUN_SEQ RUN_ANNOT --names seq,annot
```

## What it is worth

One split, the project's own: `test / fold_ens`, fold 2, seed 0, macro over the 88 pairs. Both arms reuse the
final model's dedup cache, so all three train on exactly the same pairs.

| arm | AUROC | **AUPRC** | MCC | AUPRC on the matched subset |
|---|---|---|---|---|
| sequence only (`runs_h/P/final`) | 0.8907 | **0.7351** | 0.6503 | 0.7964 |
| **+ annotation** (`runs_h/P/annot/cv_annot`) | 0.8965 | **0.7551** | 0.6589 | **0.8147** |
| annotation only (`cv_annotonly`) | 0.7533 | 0.4998 | 0.3626 | 0.6113 |

**+0.0200 AUPRC**, which is 4.3× this pipeline's measured one-run sd (0.0047) and 3.0× its paired-difference sd
(0.0066). Per pair: median +0.0092, better in **57 of 88** (sign test P = 0.0073, Wilcoxon P = 0.0022).

Three things make that number believable rather than merely large.

**1. It survives the matched subset.** Scored on all test positives but only the test negatives that sit in
their matched positive's own representative transcript — where the annotation branch cannot gain anything by
naming the gene, its biotype or its length, because both classes are inside the same one — the gain is
**+0.0183** against +0.0200 on the whole test part. Almost nothing of it was the draw.

**2. The gain goes the wrong way for an artefact.** Across pairs, the gain is *positively* correlated with the
share of negatives drawn from the positive's own transcript (Pearson r +0.19, Spearman +0.29; on the matched
subset r +0.34). If the annotation were separating the classes by gene identity, the pairs whose negatives come
from elsewhere would gain the most. They gain the least.

**3. It is where the biology says it should be.** The gain is concentrated in the pairs with enough data to fit
a metagene: **+0.0545 and better in 23 of 25** for pairs with ≥ 1,000 test positives, against +0.0063 and
30 of 63 below that. The largest gains are m6A — TAIR10 +0.126, panTro5 +0.124, rn6 +0.115, mm10 and hg38
behind them — the modification whose metagene profile (a peak just past the stop codon, last-exon preference)
is the strongest in the literature and the one WHISTLE's +0.15 AUC came from. The losses are small Nm pairs:
mm10__Gm (26 test positives) −0.124, Cybja1__D (32) −0.115.

### The warning that came with it

The annotation-only baseline the spec marks [BAT BUOC] (E.1) is **not** reassuring on its own, and it is the
reason for the two tests above. Logistic regression on the 41 features alone, per pair, on the frozen test part:

| features | median AUROC | > 0.6 | > 0.8 |
|---|---|---|---|
| all 41 | **0.735** | 74/88 | 39/88 |
| all but the `tx` group | 0.736 | 71/88 | 48/88 |
| `seq` (3 GC columns) | 0.643 | 52/88 | 21/88 |
| `exon` | 0.617 | 48/88 | 27/88 |
| `pos` | 0.586 | 40/88 | 31/88 |
| `tx` | 0.553 | 34/88 | 27/88 |
| `ambig` | 0.543 | 24/88 | 10/88 |
| `region` | **0.499** | 4/88 | 0/88 |

Read it this way: the **region class carries nothing** (median 0.499) — the negative sampler matched it, and
the positive-to-negative total-variation distance over the seven classes has median 0.014. No single group
carries the 0.735 either, and dropping the whole `tx` group changes it by 0.001, so the signal is not "which
gene is this". What does separate the classes, in the pairs where something does, is **position** — and in the
clearest case that is literally the right answer: `rel_pos_tx` is 0.296 for the dihydrouridine positives of
*S. cerevisiae* and 0.526 for their negatives, because D sits at position 16–17 of a tRNA and the negatives are
other uridines spread along the same tRNA. Predicting which uridine is the modified one is the task, not a leak.

One number here is a caveat rather than a finding: `seq`, three GC columns, reaches 0.643. The classes differ
in GC content beyond the matched central 5-mer, which is a property of the draw — but it is *sequence*
information, available to the sequence model too, so it is not something the annotation branch gains by.

## What the metadata gives instead of features

`extract_meta.py` recovers, for each positive, the assays that called it, the cell lines or tissues, the GEO
series and the GEO samples. None of it is a model input — a negative has none of it. What it buys:

* **Leave-one-technology-out is now possible** (spec A.6 Test A, E.2), on **20 pairs** with at least two assays
  and 1,000 sites: `hg38__m6A` (21 assays: m6A-seq 596,095 sites, MeRIP-seq 383,983, miCLIP 244,020),
  `mm10__m6A` (10), `hg38__m5C` (9: Bisulfite-seq, m5C-RIP-seq, RedaCT-seq …), `hg38__I` (17), `rn6__m6A`,
  `sacCer3__m6A` (m6A-seq / MAZTER-seq), `TAIR10__m6A` (m6A-seq / miCLIP), `danRer11__m6A`, `BDGP6__m6A`,
  `hg38__ac4C`, `hg38__m7G` and 9 more. 46 distinct assay names over 3,136,905 positive site-labels.
* **The decision on Part C**, the enzyme / context vector, on measured ground: 58.1 % of positive site-labels
  were called by a single assay, 51.4 % name one cell line or tissue (mean 2.73), 62.8 % one GEO series and
  **33.1 % one GEO sample** — the spec's §C.8 threshold is ~30 %, so on that test alone it is marginal. But the
  decisive reason is structural and is the spec's own algebra (§C.5): a **negative belongs to no sample**. The
  only vector it could be given is its matched positive's, and then the vector is constant inside every matched
  group, so it cannot change the ranking of a positive against its own negatives. §C.6's Test 1 would have to
  come out at zero by construction. Part C is therefore not implemented, and that is a result, not a gap.

See `AUDIT_G.md` for the rest of the spec's Part G, answered with file and line references.

### Why the warning and the result can both be true

`audit.py strategy` recomputes, for every negative of the 88 pairs, whether it sits in the same representative
transcript as the positive it stands against: **62.2 %** do. Across pairs that share is correlated with the
annotation-only AUROC at **r = −0.615** — so the probe's separability really does come from the pairs whose
negatives were drawn from elsewhere. It just does not matter, and this is why:

| pairs | annotation-only AUROC (median) | the **sequence** model's AUPRC (median) | gain from annotation |
|---|---|---|---|
| negatives mostly elsewhere, `same_tx` < 0.2 (n = 28) | 0.974 | **0.998** | +0.0100, median +0.0000, better 11/28 |
| negatives mostly in the same transcript, ≥ 0.6 (n = 27) | 0.671 | 0.684 | **+0.0377**, median +0.0301, better 22/27 |

Where the draw made the two classes separable by annotation, the sequence model is already at 0.998 and there
is nothing left to take. The gain comes from the other half — the pairs where both classes are inside the same
transcript and the only thing annotation can say is *where* in it the site sits. The eight pairs with
annotation-only AUROC above 0.99 (`Ntab_TN90__D`, `ASM584v2__D`, `hg38__m2,2G`, …) move by between −0.007 and
+0.038, and five of them by less than 0.004.

## Which feature does which modification use

`panrm_train.py --annot_perm DIR` shuffles one annotation column among the test rows of one pair, keeping its
marginal distribution, and measures what that pair's AUPRC loses. It costs almost nothing, because the two
branches are concatenated and never interact before the head: the sequence encoder runs **once** per pair and
only `annot()` + `score()` are re-run per permutation, so all 88 x 41 permutations take 40 seconds. That is a
property of the design, not an approximation.

Top of the ranking, mean AUPRC lost over the 88 pairs (`runs_h/P/annot/perm/annot_perm.csv`):

| feature | mean | max on one pair |
|---|---|---|
| `signed_log_dist_stop` | +0.0086 | 0.0964 |
| `log_dist_jx_any` | +0.0075 | 0.0611 |
| `log_dist_TSS` | +0.0048 | 0.0830 |
| `biotype_tRNA` | +0.0041 | 0.0722 |
| `signed_log_dist_up_jx` | +0.0033 | 0.0582 |
| … | | |
| `gc_41`, `annot_full`, `annot_gene_only`, `biotype_{none,lncRNA,sno_sn_RNA}` | +0.0000 | ≤ 0.0057 |
| `biotype_rRNA` | **−0.0001** | **0.0552** |
| `biotype_pseudogene` | −0.0003 | 0.0050 |

A zero in the mean column is **not** a reason to drop a feature. Two reasons: permutation splits the credit of
correlated columns (`gc_41` scores 0.0000 while `gc_201` scores 0.0025, and shuffling one leaves the other to
carry the pair), and the mean hides per-case importance (`biotype_rRNA` is worth nothing on 87 pairs and 0.055
on one).

Per modification (`annot_perm_by_mod.csv`), the structure is the result:

| modification | Σ of positive drops | what it reads |
|---|---|---|
| m7G (1 pair) | 0.393 | `log_dist_TSS` **+0.0830**, `region_antisense` +0.0454, `signed_log_dist_stop` +0.0444 |
| m6A (12) | 0.217 | `signed_log_dist_stop` **+0.0362**, `log_dist_jx_any` +0.0315, `signed_log_dist_up_jx` +0.0191 |
| ac4C (7) | 0.099 | `region_ncRNA_exon` +0.0112, `log_dist_jx_any` +0.0108 |
| m5C (8) | 0.074 | `log_dist_jx_any` **+0.0150**, `signed_log_dist_stop` +0.0104, `region_intron` +0.0051 |
| m1A (3) | 0.058 | `log_dist_TSS` **+0.0140**, `biotype_tRNA` +0.0047 |
| m2,2G (2) | 0.039 | `biotype_tRNA` **+0.0361**, and almost nothing else |
| D (12) | 0.022 | `biotype_tRNA` +0.0127 |
| Am (4) | **0.014** | nothing above +0.004 |

m6A reads metagene position and junction proximity — the stop-codon peak and VeloRM's junction effect. The
tRNA modifications (D, m2,2G, m1G, m5U, Y) read `biotype_tRNA`, `is_single_exon` and `rel_pos_tx`: *am I in a
tRNA, and where in it*. m7G and m1A read the 5' end. The four Nm modifications read almost nothing, which is
the spec's own §C.2 warning measured — the positional specificity of Nm comes from a guide snoRNA, not from
anything a GFF knows.

The same feature reverses sign between modifications:

```
signed_log_dist_stop   m7G +0.0444   m6A +0.0362   …   m5U +0.0000   D  -0.0001
biotype_tRNA         m2,2G +0.0361   m1G +0.0217   …   m7G -0.0013   ac4C -0.0047
log_dist_jx_any        m6A +0.0315   m7G +0.0239   …    Am -0.0016   m1G -0.0478
```

`log_dist_jx_any` is worth +0.0315 AUPRC to m6A and **costs m1G 0.0478** — one shared branch being actively
misled by a feature one modification should not read at all. That is the measurement the gate below answers.

## The gate: letting each modification choose (`--ann_gate`)

```
g = softplus(g_glob + g_mod[mod] + g_sp[species] + g_ds[pair])        # 41 values
a_emb = ann(g * (a - ann_mu) / ann_sd)
```

**5,412 parameters** (41 + 16x41 + 27x41 + 88x41), 691,636 -> 697,048, +0.8 %. `g_glob` is initialised at
`log(expm1(1))` and the three other levels at zero, so `softplus` starts at exactly 1 and the model begins
life as the ungated one. Each level carries the head's own weight decay (`--head_wd_mod/_sp/_ds`), so a thin
pair's gate is pulled back towards its modification's — the same ANOVA shrinkage the head uses, for the same
reason.

Three properties that made this the design to try first:

* **Multiplicative, so it is not absorbed.** A per-dataset vector *concatenated* to the representation adds
  `s_d · w_s` to every row of that dataset and is taken up exactly by `b_d`, so it cannot reorder a positive
  against its own negatives. That is the arithmetic behind this project's `--cond none` measuring −0.0001
  (p 0.72), and it is why the honest version of "let the model choose per modification" has to change what the
  branch *computes*, not what is added to it.
* **It gates after standardisation**, so a closed gate reads the feature as its own training mean —
  "uninformative" — rather than as a literal 0, which for `signed_log_dist_stop`, `is_last_exon` and several
  others is a meaningful value.
* **The gate is the figure.** `softplus(g_glob + g_mod)` is a 16 x 41 matrix of "how wide each modification
  opens each feature", written out by `scripts/annot/gate.py` next to the per-species and per-pair versions.
  It is the spec's §C.7 attribution matrix, learned rather than measured after the fact.

Nothing is dropped: the gate only rescales, so every feature stays available to every pair.

`--ann_gate_l1` adds an L1 on the gate averaged over the 88 (pair, modification, species) triples, to make the
selection sparse rather than merely uneven. Nothing calibrates that coefficient yet; the two arms in
`scripts/annot_gate.sbatch` are 0 and 0.01, and the gate dump says whether 0.01 did anything.

### What the gate turned out to be worth

Same split, same dedup cache, same seed, same early-stopping rule as every arm above.

| arm | macro AUPRC | matched subset | vs ungated |
|---|---|---|---|
| sequence only | 0.7351 | 0.7964 | |
| **+ annotation, ungated** | **0.7551** | 0.8147 | — |
| + annotation, gated (`--ann_gate`) | 0.7543 | **0.8152** | **−0.0008** |
| + annotation, gated, `--ann_gate_l1 0.01` | 0.7482 | 0.8068 | −0.0069 |

**The gate buys interpretability, not accuracy**, and the validation set says so even more plainly than the
test set does — by disagreeing with it:

| arm | best epoch | **validation** macro AUPRC | **test** macro AUPRC |
|---|---|---|---|
| ungated | 13 of 23 | 0.7780 | **0.7551** |
| gated | 18 of 28 | 0.7800 | 0.7543 |
| gated + L1 0.01 | 20 of 30 | **0.7841** | 0.7482 |

On validation the gate arms are ahead (+0.0020, +0.0061); on test they are behind (−0.0008, −0.0069). The sign
flips between the two sets, and every one of these differences is smaller than or comparable to the measured
one-run sd of 0.0047. The honest reading is not "the gate is slightly worse" but **"one split and one seed
cannot tell these three apart"**. The L1 arm is the largest difference on test and the best on validation, so
not even its direction is established; what is established is that L1 0.01 does bite — the global gate's
minimum falls from 0.577 to 0.040 and the normalised spread across modifications rises from 0.567 to 2.34.

The per-pair picture says the same: gate vs ungated is mean −0.0009, median +0.0036, better in 52 of 88, and
every large swing is on a pair with about 20 test positives (`BDGP6__Y` +0.150, `ASM27560v1__ac4C` −0.155).
Restricted to the 25 pairs with ≥ 1,000 test positives it is +0.0014 and better in 17 of 25.

**And the argument that motivated the gate did not survive it.** The case for gating was that
`log_dist_jx_any` costs m1G 0.0478 AUPRC in the ungated branch, which a gate could close. On the gated model
it costs m1G **0.0534** — slightly worse, not fixed. The most likely reason is that `sacCer3__m1G` has 33 test
positives; its `g_ds` level is pulled towards zero by `--head_wd_ds` and a 0.05 AUPRC loss on one pair of 88 is
invisible in the pooled gradient. The gate differentiates where there is data to differentiate on, which is
also where the ungated branch was already adequate — which is exactly the shape of a tie.

What the gate does deliver is the matrix, and after normalisation it agrees with the permutation importances
where those are best determined. m6A, the largest group, opens `signed_log_dist_stop` (1.38 relative to the
other modifications), `log_dist_jx_any` (1.26) and `signed_log_dist_up_jx` (1.22) — the same three features,
in the same order, that permutation ranks first for m6A — and shuts `rel_pos_tx` hardest (0.58). m1A opens
`log_dist_TSS`, m1G and m2G open `rel_pos_tx`, m5C opens `gc_201` and `signed_log_dist_stop`. On the small
modifications (m2G at 5 pairs, m2,2G at 2, m7G at 1) the two methods disagree, and neither is determined there.

On the gated model the reliance sharpens where the gate opened: m6A's `signed_log_dist_stop` permutation cost
rises from +0.0362 to +0.0469.

**Read the gate down a column, never across a row.** It is identified only up to a per-feature scale —
multiply column *j* of the gate by *c*, divide column *j* of `ann.0.weight` by *c*, and the function is
unchanged — so "which feature does m6A open widest" is not a question the raw gate can answer, and the raw
numbers invite exactly that error. `gate.py` therefore writes
`gate_by_modification_normalised.csv` (each column divided by its mean over the 16 modifications) and prints
that; the unnormalised files are kept only because the pair-level one is what the model literally computes.


## Into figure 2

Two panels were added to the landscape figure on 2026-11-11, both from the recovered metadata, both written by
`scripts/annot/landscape.py` into `prep_h/annot/audit/` and only read by the panels:

**e, the evidence behind each modification's positives.** Of the 88 pairs, **34 rest on a measurement** (27
with a GEO series, 6 with an assay but no study id, 1 identified only by its publication) and **54 on
compiled annotation** (43 MODOMICS, 6 an editing database -- FairBase, DARNED, RADAR -- and 5 a snoRNA guide
database). m6A is 2.46 M peak calls from 21 assays; m1G is 166 positions out of the biochemical literature.
Both are "a positive" to the loss. This panel is why a per-modification number in this paper has to be read
with its row in mind, and it is the spec's Part F step 1 ("bang nay cho thay ngay cau truc confounding").

**f, where those positives sit on the transcript**, from the 41 features. It splits the sixteen into the
mRNA-resident ones (ac4C 75 % CDS, m6A 50 % CDS and 29 % 3'UTR, inosine 42 % **intron**) and the tRNA-resident
ones (m1G 99 % ncRNA exon, m5U 99 %, m2,2G 93 %, D 88 %). The panel draws the composition only; the median
position along a tRNA is computed beside it into `landscape_by_mod.tsv` and was a column in the panel until
the user took it out on 2026-11-11. It is taken over the sites that are in one -- selected by the `biotype_tRNA` feature, not by a length window,
which let 107 nt snoRNAs in and put Cm at 62 instead of at 32 -- with the share of the row's positives those
sites are. **Eleven of the sixteen land on their canonical position, without being told it:**

| | | | | | |
|---|---|---|---|---|---|
| m1G 9 | m2G 10 (IQR 2) | Gm 17 | D 19 (IQR 4) | m2,2G 26 (IQR 6) | Cm 32 (**IQR 0**) |
| Y 39 | m7G 46 (**IQR 1**) | m5C 48 (IQR 2) | m5U 54 | m1A 58 (IQR 2) | |

against m1G9, m2G10, Gm18, the D-loop at 16-20, m2,2G26, Cm32, the anticodon-loop pseudouridines at 38-39,
m7G46, m5C48-50, the T-loop ribothymidine m5U54 and m1A58. The number is grey rather than accent where the
IQR passes 15 nt, which marks the ones that really do occupy several positions (Y at 13/32/38-39/55, m1G at
9 and 37). Inosine is below the 100-site floor and is not printed, but its 46 tRNA sites sit at **position 34
with an IQR of 1** -- the wobble inosine. That is as direct a check of the whole feature pipeline as exists in
this folder: nothing in it was given a tRNA coordinate system, a position number or a modification's identity.

One share in panel f is partly an artefact and the panel says so: `intergenic` means "no transcript on this
strand in the GFF", 7.4 % of positives land there, and **50.3 % of those are called exonic by the source
database** -- 94-97 % for the four Nm modifications, whose sites RMBase placed against Ensembl while this
project reads NCBI RefSeq. It is very likely part of why annotation is worth 0.014-0.040 AUPRC to Nm against
m6A's 0.217.
