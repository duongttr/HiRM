# HiRM — one model for 16 RNA modifications across 27 species

HiRM (**Hi**erarchical cross-species **R**NA **M**odification model) predicts RNA modification sites from
sequence. One shared model covers **88 species–modification pairs**: 16 modifications in 27 species from all
three domains of life. It comes in two variants — **HiRM-S**, which reads sequence only, and **HiRM-ST**, which
adds 41 transcript-context features.

This repository holds everything needed to run the model, retrain it, and reproduce the paper's figures and
tables.

## What it does

| | Macro test AUPRC |
|---|---|
| HiRM-S (sequence) | 0.735 |
| HiRM-ST (sequence + transcript context) | 0.755 |
| 11 existing and retrained methods | 0.190 – 0.642 |

- **Sharing is what makes it work.** One shared model beats one model per pair by 0.181 AUPRC, most for the
  pairs with fewer than 1,000 sites — and 52 of the 88 pairs are that small.
- **It transfers to species it has never seen.** For a withheld species, HiRM-S is not significantly different
  from a model trained on that pair's own labels (AUPRC 0.525 vs 0.513, P = 0.39).
- **It is small and fast.** 0.683 M parameters, ~53,000 windows per second on one GPU.
- **The benchmark is homology-aware.** Sites within eight mismatches over the central 41 nt form one group, and
  a group goes whole to one partition, so no test site has a homologous training counterpart. Removing this
  control raises macro test AUPRC by 0.075, and by 0.171 for the test sites closest to the training data, so
  accuracies from splits without it are not comparable.

## Quick start: score your own sequences

No training data needed — just the weights.

```bash
pip install -r requirements.txt

cd inference
python hirm_predict.py --weights ../weights/HiRM-S_seed0.pt \
                       --input example_input.csv --out scored.csv
```

`example_input.csv` is a table with two columns:

| column | meaning |
|---|---|
| `seq` | the sequence centred on the candidate base: odd length, at most 1001 nt, A/C/G/U (T accepted, anything else read as N, shorter sequences padded with N) |
| `pair` | which species–modification pair to score it as, e.g. `hg38__m6A` |

The output adds a `probability` column. To see all 88 pair names:

```bash
python hirm_predict.py --weights ../weights/HiRM-S_seed0.pt --list-pairs
```

HiRM-ST additionally needs the 41 transcript-context features per row, as a numpy array in the same row order
(`--features feats.npy`); their names and order are in `inference/annotation_columns.json`.

Running the command above on `example_input.csv` reproduces `example_output_expected.csv`.

**The predictor is not a re-implementation.** `scripts/make_release_predictor.py` lifts the model classes out of
the training code verbatim, so it cannot drift from the trained model, and it refuses to write the file unless
it reproduces the probabilities the training run itself saved. The check is in
`inference/hirm_predict_verification.csv`: the largest difference is 1.7 × 10⁻³ of a probability, Spearman
≥ 0.99998, AUROC unchanged to four decimals. (The residual is GPU mixed precision against CPU float32; the same
gap appears between two GPU runs of the unchanged trainer.)

## Repository layout

```
inference/     standalone predictor, a runnable example, the 41 feature names, final_args.txt
weights/       HiRM-S (3 seeds) and HiRM-ST, as PyTorch state dicts with their configuration
predictions/   per-site probabilities of HiRM-S on the independent test set, all 88 pairs
configs/       config.json of all 117 runs in the paper (final, ablations, hold-outs, baselines)
scripts/       data preparation, training, evaluation, external validation, release tooling
requirements.txt
```

The entry point for training and for every read-only analysis mode is `scripts/panrm_train.py`; run it with
`--help`. The exact configuration behind the published model is `inference/final_args.txt`.

## Re-evaluating the published model without a GPU

`predictions/HiRM-S_seed0_test_predictions.parquet` holds the probability of **every** independent-test site for
all 88 pairs, with its row identifier and label, so the per-pair numbers can be recomputed directly:

```python
import pandas as pd
from sklearn.metrics import average_precision_score
d = pd.read_parquet("predictions/HiRM-S_seed0_test_predictions.parquet")
macro = d.groupby("pair").apply(lambda g: average_precision_score(g.label, g.prob))
print(f"{len(macro)} pairs, macro test AUPRC {macro.mean():.4f}")      # 0.7351
```

`configs/` holds the configuration of every run in the paper, named after its run directory, so any reported arm
can be identified exactly: encoder, head levels, fold, seed, epochs, early stopping and sampling.

## Training

```bash
python scripts/panrm_train.py --data <prepared data> --out <run dir> --tag final \
       $(cat inference/final_args.txt) --fold 2 --seed 0 --share all
```

HiRM-S trains for at most 30 epochs with early stopping after five epochs without improvement of the
macro-averaged validation AUPRC. HiRM-ST is trained from scratch with the same configuration plus
`--annot <feature store>`, for at most 40 epochs with patience 10, because its extra branch converges more
slowly. Validation metrics, model selection and the per-pair decision thresholds use a class-stratified subset
of at most 20,000 validation rows per pair (`--val_cap`). Aggregate a finished run with `scripts/cv.py`.

The benchmark is built from six databases — RMBase v3, m6A-Atlas v2, m5C-Atlas, OpenAc4C, m7GHub v2 and Ψ-Atlas
— with genomes and annotation from Ensembl and NCBI; the assembly accession and annotation release of each of
the 27 species are listed in the paper's Supplementary Table S2. The preparation scripts map every record to its
genome, merge records at the same position while keeping each record's own modification, cut 1,001-nt windows,
sample five context-matched negatives per positive, group sites by homology and split the groups 64:16:20.
Deduplication then drops training pairs whose core still matches a validation or test site: 220,188 of the
2,007,852 built pairs, leaving 1,787,664.

`scripts/panrm_train.py` also has modes that load a finished run and write nothing into it:

| Flag | What it does |
|---|---|
| `--knockout DIR` | rescore with one head component switched off |
| `--score_heads` | score every held-out pair through every other species' head |
| `--ism DIR` | in-silico mutagenesis |
| `--dump_embed` | the 256-d representation of a sample of test sites |
| `--score_seqs FILE` | score arbitrary sequences through a trained run |
| `--cross_mod_overlap DIR` | each test positive's closest training site of a *different* modification |
| `--dump_train_pairs DIR` | every built training pair with its deduplication verdict |

### Notes on reproducing exactly

Paths inside the scripts are absolute, as they were run on the cluster that produced the paper. They are kept
as they ran rather than rewritten, so the published commands are literally the ones used; change the root to
your own location.

Results were produced on one NVIDIA RTX PRO 6000 with mixed precision. Two runs of the unchanged trainer differ
by about 1e-3 in a single probability and by 0.005 in macro test AUPRC (the measured run-to-run standard
deviation is 0.0047). Differences below that are noise, not a change.

## What is not here

- **The manuscript.** It is not published yet.
- **The built data and run outputs** (434 GB). They are rebuilt by the preparation scripts from the sources
  described above.
- **Job-submission and queue scripts.** The Slurm files and pipeline drivers only run on our own server and
  hardcode its paths; they are of no use elsewhere.

## Citation

The paper is under review. Citation details will be added here on acceptance.

## Licence

MIT, see `LICENSE`.
