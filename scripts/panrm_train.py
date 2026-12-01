"""PanRM on SubRNAMod (1001 nt), one fold of K-fold per call. Port of notebooks/07_shared_cnn_bilstm.ipynb.

Same model, loss, sharing and cross-dataset dedup as 07; what changes is the data side:
  * data = prepare.py output: seq_1001.npy (memmap) + meta.parquet with part (-1 test, 0..4 fold) and pairID;
  * fold k: train on the other folds, validate on fold k (capped at --val_cap rows per dataset, class ratio kept),
    test once on the fixed test part;
  * dedup: 41 nt cores compared by one-hot matmul on the GPU (41 - max matches = min mismatches); besides 07's
    other-dataset rules it also drops training pairs within --dedup_max_mismatch of the dataset's OWN validation /
    test positives (--dedup_self, default on), because SubRNAMod has no homology-controlled split;
  * a checkpoint after every epoch, so a killed job resumes; a finished run (results.csv present) is skipped.

usage: python panrm_train.py --data /work/panrm/prep --out /work/panrm/runs --fold 0 --seed 0 [--share all|none]
"""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--fold", type=int, required=True, help="validation fold 0..4; -1 = train on all five folds (no validation)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--encoder", default="cnnbilstm", choices=["cnnbilstm", "hirm2", "pairnet", "gatednet", "rnafm", "rnafm_ft", "evormd", "rnamodx", "ymodpred", "multirm", "transrnam", "cnnbase", "splicebert", "hyenadna", "dnabert2", "ntv3", "splicebert_ft", "hyenadna_ft"])
p.add_argument("--share", default="all", choices=["all", "none"])
p.add_argument("--loss", default="pair", choices=["pair", "bce"])
p.add_argument("--no_context_match", action="store_true")
p.add_argument("--holdout_species", default="")
p.add_argument("--knockout", default="", help="do not train: score every pair of the run in --out with each "
               "component of the four-level head switched off in turn (and only glob+mod kept), writing "
               "knockout.csv and the predictions into THIS directory -- never into the run's own")
p.add_argument("--dump_train_pairs", default="", help="do not train: write every context-matched training pair "
               "(positive row, negative row) of every pair, with the deduplication verdict for each, to "
               "train_pairs.parquet in the given directory. Round 2, question 2 asked for the retained row ids. "
               "Needs --dedup_cache_from so the mask is the one the published run used.")
p.add_argument("--cross_mod_overlap", default="", help="do not train: for every test positive of every pair, "
               "the smallest mismatch over the 41 nt core to a TRAINING row of a pair with a DIFFERENT "
               "modification (its training POSITIVES), and whether the same genomic coordinate carries a "
               "training row -- positive or negative -- of another modification. Round 2, question 7: "
               "deduplication only ever compared within one "
               "modification, so this is the overlap it could not remove. Writes cross_mod_overlap.parquet "
               "into the given directory and touches nothing else.")
p.add_argument("--knockout_datasets", default="", help="--knockout: score these pairs (comma-separated) instead "
               "of the trained ones. Held-out pairs are allowed, so a leave-one-species-out model can be knocked "
               "out on the species it never saw -- needed for the three modifications that exist in one species "
               "only (hg38 m7G, sacCer3 m1G, sacCer3 m5U), whose modification row is still at its random "
               "initialisation in their own hold-out run. DATASETS_ALL is untouched, so the checkpoint still loads.")
p.add_argument("--knockout_configs", default="", help="--knockout: only these configurations, comma-separated "
               "(full, no_glob, no_mod, no_sp, no_pair, glob_mod). Default: all six.")
p.add_argument("--score_heads", action="store_true",
               help="do not train: load model.pt from the run these flags name and score every held-out pair "
                    "through every head of its own modification, writing cross_heads.csv")
p.add_argument("--score_seqs", default="", help="do not train: score arbitrary sequences with the model in --out. "
               "PATH is a parquet with columns id, dataset, seq (RNA or DNA letters, odd length >= the model window, "
               "the candidate base at the centre) and optionally row (a meta.parquet row whose annotation block the "
               "sequence borrows). Writes PATH with a logit column added, as <PATH stem>_scored.parquet")
p.add_argument("--score_cross", type=int, default=0, help="do not train: score up to N test positives of every "
               "pair through the head of every pair of a DIFFERENT modification (and its own head), writing "
               "cross_mod_scores.parquet in the run dir. The cross-modification specificity test of supplementary S3d")
p.add_argument("--score_feats", default="", help="--score_seqs: a .npy float32 [rows of PATH, annotation "
               "features], RAW (as feats.npy; the model standardises), aligned to PATH's rows -- for sequences that "
               "are not rows of the store, with features computed by scripts/annot/annot_features.py")
p.add_argument("--score_levels", default="glob,mod,sp,ds", help="--score_seqs: which levels of the four-level "
               "head to use. 'glob,mod' is zero-shot for a species the model has never seen: its species and "
               "pair rows do not exist, so they contribute exactly nothing -- the regime of figure 4's held-out runs")
p.add_argument("--ism", default="", help="do not train: in-silico mutagenesis of the model in --out, writing "
                                         "ism_<dataset>.npz into this directory")
p.add_argument("--dump_embed", default="", help="do not train: write the encoder embedding of a sample of "
                                                "test sites from the model in --out into this parquet")
p.add_argument("--embed_n", type=int, default=150, help="sites per (pair, label) for --dump_embed")
p.add_argument("--ism_datasets", default="", help="comma-separated pairs to run instead of one per "
                                                  "modification; for the cross-species comparison")
p.add_argument("--ism_n", type=int, default=400, help="test positives per modification for the fine sweep")
p.add_argument("--ism_flank", type=int, default=25, help="+-nt mutated one base at a time")
p.add_argument("--ism_wide", type=int, default=100, help="+-nt for the whole-window profile")
p.add_argument("--ism_wide_n", type=int, default=100, help="positives for the whole-window profile")
p.add_argument("--ism_groups", default="", help="parquet with columns dataset, group, row (meta row ids): run the "
               "sweep once per (dataset, group) on that group's test positives only, writing "
               "ism_<tag>_<dataset>__<group>.npz; the selection rule inside a group is unchanged (called positives "
               "in test order, first --ism_n)")
p.add_argument("--ism_shuffle_seed", type=int, default=-1, help="with --ism_groups: shuffle each group's test "
               "positives with this seed before taking the first --ism_n called ones, so the sites are a random "
               "genome-wide sample rather than the first rows of the test set (which are the start of chr1)")
p.add_argument("--bench_speed", type=int, default=0,
               help="do not train: time the forward pass over N random windows and print one JSON line. Uses "
                    "build_model(), so the architecture timed is the one the script would train")
p.add_argument("--print_name", action="store_true",
               help="print the run directory name these flags produce and exit, so a queue generator never "
                    "has to guess it")
p.add_argument("--holdout_datasets", default="",
               help="comma list of species-modification pairs to build NO training pairs for, while still "
                    "scoring them with their own head. This is the leave-pairs-out test: a held-out pair's "
                    "per-dataset head slot is zero-initialised and never receives a gradient, so a linear "
                    "residual contributes nothing and the pair falls back to global+modification, whereas a "
                    "prototype head has n_pairs=0, hence shrinkage weight 0, and falls back to its "
                    "modification's prototype BY CONSTRUCTION. Macro AUPRC over all 88 pairs cannot separate "
                    "those two -- on a pair with plenty of data the prototype is only a laggier version of what "
                    "the residual does directly -- so this is the benchmark that can.")
p.add_argument("--datasets", default="", help="comma list; empty = all")
p.add_argument("--only_mod", default="", help="keep only the pairs of this one modification (exact name, e.g. "
               "m2,2G, which a comma list cannot express) -- the one-model-per-modification control")
p.add_argument("--exclude", default="", help="comma list of datasets to leave out")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--patience", type=int, default=5)
p.add_argument("--batch_pairs", type=int, default=256)
p.add_argument("--max_pairs_per_dataset", type=int, default=30000)
p.add_argument("--min_pairs_per_dataset", type=int, default=256)
p.add_argument("--min_steps_per_epoch", type=int, default=8)
p.add_argument("--val_cap", type=int, default=20000)
p.add_argument("--dedup_max_mismatch", type=int, default=8)
p.add_argument("--no_dedup", action="store_true")
p.add_argument("--no_dedup_self", action="store_true")
p.add_argument("--no_dedup_cross", action="store_true", help="keep training pairs homologous to other datasets (E1b)")
p.add_argument("--lr", type=float, default=None, help="default: the encoder's notebook value")
p.add_argument("--weight_decay", type=float, default=0.01)
p.add_argument("--warmup_steps", type=int, default=200)
p.add_argument("--cosine", action="store_true", help="after warmup, cosine-decay the learning rate to 0 over --epochs (same schedule in the fold-0 and the fixed-epoch run)")
p.add_argument("--wsd", type=float, default=0.0, help="warmup-stable-decay: constant lr, then linear decay to 0 over the last WSD fraction of --epochs")
p.add_argument("--avg_last", type=int, default=0, help="validate and keep the uniform average of the last N epoch-end weights (checkpoint averaging)")
p.add_argument("--optimizer", default="adamw", choices=["adamw", "sfadamw", "muon"],
               help="sfadamw: schedule-free AdamW (pip schedulefree, no lr schedule); muon: Muon on conv / BiLSTM / linear matrices, AdamW on the rest")
p.add_argument("--muon_lr", type=float, default=None, help="default: --lr (the Muon update is RMS-matched to AdamW)")
p.add_argument("--predict_batch", type=int, default=1024)
p.add_argument("--tag", default="")
p.add_argument("--encoder_lr", type=float, default=2e-5, help="rnafm_ft / evormd: learning rate of the pretrained RNA-FM layers")
p.add_argument("--evormd_window", type=int, default=41, help="evormd: nucleotides around the centre fed to RNA-FM (paper: 41)")
p.add_argument("--w2v", default="", help="multirm / transrnam: embeddings_12RM.pkl, MultiRM's frozen 3-mer Word2Vec")
p.add_argument("--evormd_mlp_depth", type=int, default=3, choices=[1, 2, 3], help="evormd: classifier depth (paper's best: 3)")
p.add_argument("--teacher", default="", help="teacher_oof.py output (row, logit): distil from it where it has a logit")
p.add_argument("--distill_weight", type=float, default=1.0)
p.add_argument("--distill_T", type=float, default=2.0)
p.add_argument("--hier_head", action="store_true",
               help="cnnbilstm: head = modification head + zero-initialised per-dataset residual, dataset embedding zero-initialised")
p.add_argument("--ema", type=float, default=0.0, help="keep an EMA of the weights with this decay (e.g. 0.999); validate and save the EMA")
p.add_argument("--film", action="store_true", help="cnnbilstm: FiLM scale/shift of conv and BiLSTM channels from species + modification embeddings (zero-init)")
p.add_argument("--readout", default="attn,centre,max",
               help="cnnbilstm: BiLSTM output pooling(s) concatenated before the projection: attn (unconditional "
                    "attention), attnmod (attention whose query comes from the modification + species embedding), "
                    "centre, max")
p.add_argument("--no_head_ds", action="store_true",
               help="cnnbilstm: drop the per-dataset level of the head (w = w_global + w_mod only; ablation)")
p.add_argument("--head_global", action="store_true",
               help="cnnbilstm: add a third, shared level to the head (w = w_global + w_mod + w_dataset), zero-initialised")
p.add_argument("--head_wd_mod", type=float, default=None, help="weight decay of the modification level of the head (default: --weight_decay)")
p.add_argument("--head_wd_ds", type=float, default=None,
               help="weight decay of the per-dataset residual of the head: > --weight_decay shrinks a small dataset towards its modification")
p.add_argument("--ssm_state", type=int, default=64, help="hirm2: diagonal SSM state size N per channel")
p.add_argument("--ssm_layers", type=int, default=2, help="hirm2: number of bidirectional S4D blocks")
p.add_argument("--ssm_hidden", type=int, default=128, help="hirm2: channel width of the SSM stack")
p.add_argument("--ssm_impl", default="s4d", choices=["s4d", "mamba2", "mamba"],
               help="hirm2: which bidirectional state-space block -- the diagonal LTI layer implemented in "
                    "this file (default), or mamba_ssm's Mamba2 / Mamba as comparison arms")
p.add_argument("--no_head_mod", action="store_true",
               help="hirm2: drop the modification level of the head (ablation). The retired BiLSTM did this "
                    "with --hier_head off; hirm2 always builds the level, so it needs its own switch.")
p.add_argument("--no_head_glob", action="store_true",
               help="hirm2: drop the global level of the head (ablation), the counterpart of the retired "
                    "--head_global off.")
p.add_argument("--no_head_sp", action="store_true", help="hirm2: drop the species level of the head (ablation)")
p.add_argument("--head_wd_sp", type=float, default=None,
               help="weight decay of the species level of the head (default: --weight_decay)")
p.add_argument("--proto", action="store_true",
               help="hirm2: prototype term instead of a learned per-dataset head residual")
p.add_argument("--proto_momentum", type=float, default=0.99, help="EMA momentum of the prototypes")
p.add_argument("--proto_kappa", type=float, default=256.0,
               help="shrinkage of a dataset prototype towards its modification: weight = n / (n + kappa)")
p.add_argument("--cond", default="ds,sp,mod", help="cnnbilstm: conditioning embeddings added to the readout, or 'none' (ablation)")
p.add_argument("--window", type=int, default=0, help="cnnbilstm: use only the central WINDOW nt of the 1001 nt input (0 = all; ablation)")
p.add_argument("--conv_kernels", default=None, help="cnnbilstm: comma-separated widths of the parallel convolutions, e.g. 3,7,11")
p.add_argument("--sampling", default="cap", choices=["cap", "temp"],
               help="cap: up to max_pairs_per_dataset per dataset, floor min_pairs_per_dataset; temp: same epoch size, dataset share ~ n^alpha")
p.add_argument("--alpha", type=float, default=0.5, help="--sampling temp exponent")
p.add_argument("--max_repeat", type=float, default=4.0, help="--sampling temp: at most this many passes over a dataset per epoch")
p.add_argument("--stage1_epochs", type=int, default=0, help="first N epochs train only on datasets with >= stage1_min_pairs pairs")
p.add_argument("--stage1_min_pairs", type=int, default=10000)
# architecture overrides for hyper-parameter search (None = the encoder's default in ENCODERS)
for _k, _t in (("token_dim", int), ("conv_channels", int), ("lstm_hidden", int), ("lstm_layers", int), ("embed_dim", int),
               ("dropout", float), ("pair_weight", float)):
    p.add_argument(f"--{_k}", type=_t, default=None)
p.add_argument("--init_encoder", default="", help="model.pt of another cnnbilstm run: copy its sequence encoder (tok, convs, lstm, attn, proj)")
p.add_argument("--freeze_encoder", action="store_true", help="with --init_encoder: keep the copied encoder fixed, train only conditioning + head")
p.add_argument("--features", default="", help="rnafm_extract.py output dir (feats.npy + rowmap.npy); needed by --encoder rnafm")
p.add_argument("--annot", default="", help="annotation feature store from scripts/annot/ (feats.npy, "
               "norm.npz, cols.json): the features of RNA_MOD_MODEL_DESIGN_SPEC.md B.3, embedded and "
               "concatenated to the encoder's own embedding before the head")
p.add_argument("--annot_dim", type=int, default=32, help="width of the annotation embedding")
p.add_argument("--annot_group_dropout", type=float, default=0.3,
               help="probability that a training row has its whole annotation block hidden, encoded exactly as "
                    "a site whose assembly has no annotation (spec B.6): the model must stay usable on sequence "
                    "alone, which is the case this dataset's 27 species are full of")
p.add_argument("--ann_gate", action="store_true",
               help="per-level multiplicative gate over the 41 annotation features (global + modification + "
                    "species + dataset), so a modification can read a feature its neighbours ignore. Opt-in, "
                    "not default: the ungated run is the arm it is compared against, and a model trained "
                    "without it has no gate tensors to load")
p.add_argument("--ann_gate_l1", type=float, default=0.0,
               help="L1 on the gate, averaged over the 88 (dataset, modification, species) triples the data "
                    "has: pushes a feature a pair does not need towards 0, which is a closed gate and, after "
                    "standardisation, means 'read this feature as its average'")
p.add_argument("--annot_perm", default="", help="do not train: permutation importance of each annotation "
               "feature, per pair and per modification, from the model in --out")
p.add_argument("--perm_cap", type=int, default=20000, help="--annot_perm: test rows per pair")
p.add_argument("--annot_only", action="store_true",
               help="ablation (spec E.1): zero the sequence embedding and score from the annotation block "
                    "alone. A high number here is a warning, not a result -- it says the two classes differ in "
                    "annotation, which is a property of how the negatives were drawn")
p.add_argument("--dedup_cache_from", default="", help="reuse another run's dedup cache of the same fold (same pairs), e.g. for rnafm")
p.add_argument("--fixed_epochs", type=int, default=0, help="train exactly N epochs, no early stopping (needed with --fold -1)")
p.add_argument("--fixed_epochs_csv", default="", help="CSV dataset,best_epoch: per-dataset fixed epochs for --share none")
p.add_argument("--thresholds", default="", help="CSV dataset,threshold used instead of the validation MCC threshold")
args = p.parse_args()
if args.conv_kernels:
    args.conv_kernels = tuple(int(k) for k in str(args.conv_kernels).split(",") if k)

# encoder hyper-parameters as in notebooks 07 (cnnbilstm), 05 (pairnet) and 06 (gatednet)
ENCODERS = dict(
    cnnbilstm=dict(embed_dim=128, token_dim=16, conv_channels=64, conv_kernels=(3, 7, 11), lstm_hidden=128, lstm_layers=2,
                   dropout=0.3, lr=1e-3),
    # hirm2: the same conv front-end, a bidirectional diagonal state-space stack in place of the BiLSTM, no
    # conditioning embeddings, and a four-level head (global + modification + species + dataset). Defaults are
    # the winner's where they transfer; ssm_* are new and are what the reduced HPO searches.
    hirm2=dict(embed_dim=128, token_dim=16, conv_channels=64, conv_kernels=(3, 7, 11), ssm_hidden=128,
               ssm_layers=2, ssm_state=64, ssm_impl="s4d", dropout=0.3, lr=1e-3, readout="centre,max",
               cond="none"),
    pairnet=dict(embed_dim=128, conv_kernels=(3, 7, 11), layers=2, heads=4, ff_dim=256, dropout=0.1, lr=3e-4),
    gatednet=dict(embed_dim=96, motif_kernels=(7, 7, 7), context_kernel=3, context_dilations=(1, 2, 4, 8, 16, 32),
                  branches="both", gate=True, dropout=0.1, lr=1e-3),
    rnafm=dict(embed_dim=128, feat_dim=1280, dropout=0.3, lr=1e-3),       # PanRM head on frozen RNA-FM features
    rnafm_ft=dict(embed_dim=128, feat_dim=1280, dropout=0.3, lr=1e-3),    # the same head on RNA-FM fine-tuned from its weights
    splicebert_ft=dict(embed_dim=128, feat_dim=1024, dropout=0.3, lr=1e-3),  # the same head on SpliceBERT / HyenaDNA fine-tuned
    hyenadna_ft=dict(embed_dim=128, feat_dim=768, dropout=0.3, lr=1e-3),
    evormd=dict(lr=1e-3, meta_dim=128, species_dim=32),                   # EvoRMD (Genome Biol 2026) re-implemented
    rnamodx=dict(lr=1e-2, window=101, embed_dim=64, hidden=256, layers=3),  # RNA-ModX (Brief Bioinform 2024): its notebook's Adam 0.01
    ymodpred=dict(lr=1e-3, window=601, d_model=32, d_ff=128, heads=4, d_k=32, dropout=0.2),  # YModPred (BMC Biol 2025); lr not published
    cnnbase=dict(lr=1e-3, window=0, embed_dim=16, dropout=0.3),                          # baselines.py's CNNBaseline
    multirm=dict(lr=1e-3, window=51, lstm_hidden=256, attn_hidden=100, dropout=0.5),      # MultiRM (Brief Bioinform 2021)
    transrnam=dict(lr=1e-4, window=601, heads=6, proj_dim=512, dropout=0.5,              # TransRNAm (Comput Biol Med 2023)
                   attn_dropout=0.1, pos_dropout=0.2),
    **{k: dict(embed_dim=128, feat_dim=None, dropout=0.3, lr=1e-3) for k in ("splicebert", "hyenadna", "dnabert2", "ntv3")},
)
CFG = dict(pair_weight=1.0, amp=True) | ENCODERS[args.encoder]
if args.lr is None:
    args.lr = CFG["lr"]
CFG.update({k: v for k, v in vars(args).items() if v is not None or k not in CFG})
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {msg}", flush=True)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


holdout_sp = [s for s in args.holdout_species.split(",") if s]
BASE = f"{args.encoder}_{args.share}_{args.loss}" + ("_noctx" if args.no_context_match else "") + \
       ("_nocross" if args.no_dedup_cross else "") + \
       ("_holdout-" + "-".join(holdout_sp) if holdout_sp else "") + \
       ("_heldpairs" if args.holdout_datasets else "") + (f"_{args.tag}" if args.tag else "")
FOLDTAG = "full" if args.fold == -1 else str(args.fold)
if args.fold == -1 and not (args.fixed_epochs or args.fixed_epochs_csv):
    raise SystemExit("--fold -1 has no validation set: give --fixed_epochs")
NAME = f"{BASE}_f{FOLDTAG}_s{args.seed}"
# A queue line has to name this directory again for its cv.py step, and the rule above is not guessable from
# the flags: --no_context_match, --no_dedup_cross, --holdout_species, --holdout_datasets and --loss each insert
# their own marker, so `--tag no_ctx_match` lands in `hirm2_all_pair_noctx_no_ctx_match_f2_s0`, not in
# `hirm2_all_pair_no_ctx_match_f2_s0`. That guess cost three ablation arms their aggregation on 2026-11-05 (the
# training was fine; only cv.py could not find it) and was about to cost five hold-out runs the same. Generators
# ask for the name instead:  D=$(python scripts/panrm_train.py <the same flags> --print_name)
if args.print_name:
    print(NAME)
    raise SystemExit(0)
OUT = Path(args.out) / NAME
OUT.mkdir(parents=True, exist_ok=True)
# every read-only mode has to be exempt from the resume check, or it exits before it starts: the modes act ON
# a finished run, so results.csv existing is the precondition, not a reason to skip
if args.cross_mod_overlap and not (args.no_dedup or args.dedup_cache_from):
    # dedup() ends in torch.save() of dedup_<base>_f<fold>_<n>ds.pt NEXT TO the run directory, and writes
    # homolog_f<fold>.parquet when absent. A signature miss would therefore overwrite a finished run's cache
    # from what is meant to be a read-only mode, so this combination is refused rather than trusted to the caller.
    raise SystemExit("--cross_mod_overlap is read-only and must be given with --no_dedup (or --dedup_cache_from), "
                     "otherwise dedup() may rewrite the run's dedup cache")

if (OUT / "results.csv").exists() and not (args.score_heads or args.ism or args.score_seqs or args.bench_speed
                                          or args.dump_embed or args.annot_perm or args.score_cross or args.knockout or args.cross_mod_overlap or args.dump_train_pairs):
    log(f"{NAME}: results.csv exists, skipping")
    raise SystemExit(0)

# ---- data ----------------------------------------------------------------------------------------------------------
DATA = Path(args.data)
X = np.load(DATA / "seq_1001.npy", mmap_mode="r")
FEATS = None
AMP_DTYPE = torch.bfloat16 if args.encoder in ("rnafm_ft", "evormd", "splicebert_ft", "hyenadna_ft") else torch.float16     # bf16 for the 100M-parameter encoder
FEATURE_ENCODERS = ("rnafm", "splicebert", "hyenadna", "dnabert2", "ntv3")
BENCH_FM = args.encoder in FEATURE_ENCODERS and bool(args.bench_speed) and not args.features
if args.encoder in FEATURE_ENCODERS and not BENCH_FM:   # frozen foundation model: rows are precomputed features
    FEATS = np.load(Path(args.features) / "feats.npy", mmap_mode="r")
    ROWMAP = np.load(Path(args.features) / "rowmap.npy")
    CFG["feat_dim"] = FEATS.shape[1]
# ---- annotation features (scripts/annot) -----------------------------------------------------------------------
# Kept RAW here and standardised inside the model, so that hiding a group at training time writes the same
# values a site with no annotation at all has, instead of a standardised zero that reads as "average".
ANN = ANN_MU = ANN_SD = ANN_COLS = None
if args.annot:
    _ad = Path(args.annot)
    ANN = np.load(_ad / "feats.npy", mmap_mode="r")
    _nrm = np.load(_ad / "norm.npz")
    ANN_MU, ANN_SD = _nrm["mu"], _nrm["sd"]
    ANN_COLS = json.load(open(_ad / "cols.json"))
    if len(ANN) != len(X):
        raise SystemExit(f"{args.annot} has {len(ANN):,} rows, {args.data} has {len(X):,}: the two were built "
                         f"from different meta.parquet files")
    CFG["annot_features"] = int(ANN.shape[1])
    log(f"annotation features: {ANN.shape[1]} columns, {len(ANN):,} rows, group dropout "
        f"{args.annot_group_dropout}")

L = X.shape[1]
C = (L - 1) // 2
import pyarrow.parquet as pq
HAS_CONSERVED = "conserved" in pq.read_schema(DATA / "meta.parquet").names       # homology_split.py output
meta = pd.read_parquet(DATA / "meta.parquet", columns=["row", "ds", "Assembly", "modType", "label", "part", "pairID", "ctx"]
                       + (["conserved"] if HAS_CONSERVED else []))
meta["ds"] = meta.ds.astype(str)
npos = meta[meta.label == 1].groupby("ds").size()
DATASETS_ALL = npos.sort_values(kind="stable").index.tolist()
if args.datasets:
    DATASETS_ALL = [d for d in DATASETS_ALL if d in set(args.datasets.split(","))]
if args.only_mod:
    DATASETS_ALL = [d for d in DATASETS_ALL if d.split("__")[1] == args.only_mod]
DATASETS_ALL = [d for d in DATASETS_ALL if d not in set(args.exclude.split(","))]
DS_INDEX = {d: i for i, d in enumerate(DATASETS_ALL)}
ASSEMBLY = {d: d.split("__")[0] for d in DATASETS_ALL}
MOD = {d: d.split("__")[1] for d in DATASETS_ALL}
SPECIES = sorted(set(ASSEMBLY.values()))
MODS = sorted(set(MOD.values()))
meta = meta[meta.ds.isin(DS_INDEX)]
BY_DS = {d: g for d, g in meta.groupby("ds", sort=False)}
log(f"{NAME}: {len(DATASETS_ALL)} datasets, {len(SPECIES)} species, {len(MODS)} modifications, device {DEVICE} "
    f"{torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else ''}")

CTX_W = np.array([1, 2, 1, 2, 1])
DIGITS = np.array([625, 125, 25, 5, 1])


def ctx_digits(code):
    return (code[:, None] // DIGITS) % 5


def ctx_score(neg_ctx, pos_ctx):
    return ((ctx_digits(neg_ctx) == ctx_digits(pos_ctx)) * CTX_W).sum(1)


def fetch(rows):
    """X[rows] read in sorted order from the memmap, returned in the order asked."""
    rows = np.asarray(rows, dtype=np.int64)
    src, idx = (X, rows) if FEATS is None else (FEATS, ROWMAP[rows])
    if FEATS is not None and len(idx) and idx.min() < 0:
        raise SystemExit(f"{int((idx < 0).sum())} rows have no RNA-FM features: rerun rnafm_extract.py")
    if not len(rows):
        return torch.zeros((0,) + src.shape[1:], dtype=torch.from_numpy(src[:0]).dtype)
    order = np.argsort(idx, kind="stable")
    out = np.empty((len(rows),) + src.shape[1:], dtype=src.dtype)
    for i in range(0, len(order), 1 << 17):       # in blocks: src[idx[order]] in one go allocates a second copy of out,
        sl = order[i:i + (1 << 17)]               # which doubles peak memory and OOM-kills the 1536-dim feature encoders
        out[sl] = src[idx[sl]]                    # inside the job's 24 GB cgroup. Reads stay in ascending src order.
    return torch.from_numpy(out)


def as_input(t):
    """sequence tokens -> long, RNA-FM features -> float"""
    return t.long() if FEATS is None else t.float()


def fetch_a(rows):
    """annotation features of these rows, in the order asked; None when --annot was not given"""
    if ANN is None:
        return None
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        return torch.zeros((0, ANN.shape[1]), dtype=torch.float32)
    order = np.argsort(rows, kind="stable")              # read the memmap in ascending row order
    out = np.empty((len(rows), ANN.shape[1]), np.float32)
    out[order] = ANN[rows[order]]
    return torch.from_numpy(out)


def balance_1to1(g, context):
    """07's balance_rows(.., '1:1-context'): per positive the best-context negative carrying its pairID, then the
    remaining negatives until #neg == #pos. Returns (pos rows, neg rows)."""
    pos, neg = g[g.label == 1], g[g.label == 0]
    neg = neg[neg.pairID >= 0].sample(frac=1.0, random_state=0) if len(neg) else neg
    neg_all = g[g.label == 0]
    if context and len(neg):
        pctx = dict(zip(pos.row.values, pos.ctx.values))
        sc = ctx_score(neg.ctx.values.astype(np.int64), np.array([pctx.get(r, -1) for r in neg.pairID.values]).clip(0))
        neg = neg.assign(_s=sc).sort_values("_s", ascending=False, kind="stable")
    first = neg.drop_duplicates("pairID")
    first = first[first.pairID.isin(pos.row)]
    rest = neg_all[~neg_all.row.isin(first.row)].sample(frac=1.0, random_state=0)
    chosen = pd.concat([first, rest]).head(len(pos))
    return pos, chosen


def make_pairs(g, context):
    """07's make_pairs on a 1:1 subset: matched pairs, then leftover positives with leftover negatives."""
    pos, neg = balance_1to1(g, context)
    matched = neg[neg.pairID.isin(pos.row)].drop_duplicates("pairID")
    pos_m = pos.set_index("row").loc[matched.pairID.values].index.values
    rest_pos = pos[~pos.row.isin(matched.pairID)].row.values
    rest_neg = neg[~neg.row.isin(matched.row)].row.values
    n = min(len(rest_pos), len(rest_neg))
    return np.concatenate([pos_m, rest_pos[:n]]), np.concatenate([matched.row.values, rest_neg[:n]])


def cap_rows(g, cap, seed=0):
    if len(g) <= cap:
        return g
    frac = cap / len(g)
    return pd.concat([x.sample(max(1, round(len(x) * frac)), random_state=seed) for _, x in g.groupby("label")])


holdout_ds = [d for d in args.holdout_datasets.split(",") if d]
_unknown = [d for d in holdout_ds if d not in DATASETS_ALL]
if _unknown:
    raise SystemExit(f"--holdout_datasets names pairs that do not exist: {_unknown}")
holdout = [d for d in DATASETS_ALL if ASSEMBLY[d] in holdout_sp or d in holdout_ds]
TEACHER = pd.read_parquet(args.teacher).set_index("row").logit if args.teacher else None
names = [d for d in DATASETS_ALL if d not in holdout]
D = {}
t = time.time()
for d in DATASETS_ALL:
    g = BY_DS[d]
    tr = g[(g.part != -1) & (g.part != args.fold)]
    va = g.iloc[:0] if args.fold == -1 else cap_rows(g[g.part == args.fold], args.val_cap)
    te = g[g.part == -1]
    pr, nr = make_pairs(tr, not args.no_context_match) if d in names else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    D[d] = dict(pos_rows=pr, neg_rows=nr, val=va.reset_index(drop=True), test=te.reset_index(drop=True))
    if TEACHER is not None:                       # teacher logit of every pair member, NaN where the pair has no teacher
        D[d]["tpos"] = torch.from_numpy(TEACHER.reindex(pr).values.astype(np.float32))
        D[d]["tneg"] = torch.from_numpy(TEACHER.reindex(nr).values.astype(np.float32))
if FEATS is not None:
    # A store built for fold 0 alone leaves half of another fold's rows without features, and the message fetch()
    # raises counts only the first dataset it trips on. Check every part up front instead, and do not try to repair
    # it here: dropping pairs would desynchronise the cached dedup masks, which are indexed by pair position.
    gaps = {part: 0 for part in ("train", "validation", "test")}
    for d in D:
        gaps["train"] += int((ROWMAP[D[d]["pos_rows"]] < 0).sum()) + int((ROWMAP[D[d]["neg_rows"]] < 0).sum())
        gaps["validation"] += int((ROWMAP[D[d]["val"].row.values] < 0).sum())
        gaps["test"] += int((ROWMAP[D[d]["test"].row.values] < 0).sum())
    if any(gaps.values()):
        raise SystemExit(f"{args.features} has no {args.encoder} features for " +
                         ", ".join(f"{n:,} {k} rows" for k, n in gaps.items() if n) +
                         f" of fold {args.fold}: rerun rnafm_extract.py --reuse {args.features} for all folds")
log(f"pairs built in {time.time() - t:.0f}s: {sum(len(v['pos_rows']) for v in D.values()):,} train pairs")
if args.score_seqs or args.score_cross or (args.ism and args.no_dedup):
    # scoring reads only model.pt: keep a token slice of the training data, so the job fits an 8 GB session.
    # --ism reads only model.pt and the TEST rows (which dedup never touches), so with --no_dedup it can take the
    # same slice; without --no_dedup it keeps the old full load.
    if not args.no_dedup:
        raise SystemExit("--score_seqs: pass --no_dedup (the dedup masks are indexed by the full pair lists)")
    for d in D:
        D[d]["pos_rows"], D[d]["neg_rows"] = D[d]["pos_rows"][:64], D[d]["neg_rows"][:64]
        D[d]["val"] = D[d]["val"].iloc[:64]
for d in D:
    D[d]["pos"] = fetch(D[d]["pos_rows"])
    D[d]["neg"] = fetch(D[d]["neg_rows"])
    D[d]["Xval"] = fetch(D[d]["val"].row.values)
    D[d]["yval"] = D[d]["val"].label.values.astype(np.float32)
    if ANN is not None:
        D[d]["apos"] = fetch_a(D[d]["pos_rows"])
        D[d]["aneg"] = fetch_a(D[d]["neg_rows"])
        D[d]["Aval"] = fetch_a(D[d]["val"].row.values)
log(f"train/validation sequences loaded: {sum(v['pos'].nbytes + v['neg'].nbytes + v['Xval'].nbytes for v in D.values()) / 1e9:.1f} GB")

# ---- dedup ---------------------------------------------------------------------------------------------------------
KEEP, DROPPED, LEAK, LEAK_NEG, SELF_DROPPED, HOMOLOG = {}, {}, {}, {}, {}, {}


def onehot_cores(Xc):
    core = Xc[:, C - 20:C + 21].long()
    oh = F.one_hot(core.clamp(max=4), 5)[..., :4]            # N (4) matches nothing
    return oh.reshape(len(core), -1).half()


def min_mismatch_by_source(Q, sources, q_tile=16384, p_tile=65536):
    """[len(Q), len(sources)] int16: min Hamming distance of each 41 nt core in Q to each source set."""
    out = torch.full((len(Q), len(sources)), 99, dtype=torch.int16)
    if not len(Q):
        return out
    for j, S in enumerate(sources):
        if not len(S):
            continue
        S_gpu = [onehot_cores(S[k:k + p_tile].to(DEVICE)) for k in range(0, len(S), p_tile)]
        for i in range(0, len(Q), q_tile):
            q = onehot_cores(Q[i:i + q_tile].to(DEVICE))
            best = torch.zeros(len(q), device=DEVICE, dtype=torch.float16)
            for s in S_gpu:
                best = torch.maximum(best, (q @ s.T).max(1).values)
            out[i:i + q_tile, j] = (41 - best.float().round()).to(torch.int16).cpu()
        del S_gpu
    return out


def dedup():
    if args.dedup_cache_from:                     # same datasets, fold and pairs as the run that wrote it
        c = torch.load(args.dedup_cache_from, weights_only=False)
        if c["sig"]["fold"] != args.fold or c["sig"]["datasets"] != DATASETS_ALL:
            raise SystemExit(f"{args.dedup_cache_from} is for another fold or dataset list")
        for d, k in c["keep"].items():
            if d in holdout:          # a held-out dataset builds no training pairs, and build_train() is called with
                continue              # `names`, so its mask is never indexed: the cache is still valid for the rest
            if k is not None and len(k) != len(D[d]["pos_rows"]):
                raise SystemExit(f"{d}: cached dedup mask has {len(k)} rows but {len(D[d]['pos_rows'])} pairs were built")
        log(f"dedup reused from {args.dedup_cache_from}")
        return c
    cache = OUT.parent / f"dedup_{BASE.split('_tag')[0]}_f{FOLDTAG}_{len(DATASETS_ALL)}ds.pt"
    sig = dict(meta=os.stat(DATA / "meta.parquet").st_mtime_ns, fold=args.fold, datasets=DATASETS_ALL, holdout=holdout, mm=args.dedup_max_mismatch, self=not args.no_dedup_self,
               ctx=not args.no_context_match, cross=not args.no_dedup_cross)
    if cache.exists():
        c = torch.load(cache, weights_only=False)
        if c["sig"] == sig and "homolog" in c:
            log(f"dedup loaded from {cache.name}")
            return c
    mm = args.dedup_max_mismatch
    keep, dropped, self_dropped, leak, leak_neg, homolog = {}, {}, {}, {}, {}, {}
    t = time.time()
    for mod in MODS:
        dss = [d for d in DATASETS_ALL if MOD[d] == mod]
        tr = [d for d in dss if d in names]
        evalpos = [torch.cat([D[d]["Xval"][torch.from_numpy(D[d]["yval"] == 1)],
                              fetch(D[d]["test"].row.values[D[d]["test"].label.values == 1])]) for d in dss]
        trpos = [D[d]["pos"] for d in tr]
        trneg = [D[d]["neg"] for d in tr]
        if tr:
            Qp, Qn = torch.cat(trpos), torch.cat(trneg)
            owner = np.concatenate([np.full(len(D[d]["pos"]), i) for i, d in enumerate(tr)])
            Mp = min_mismatch_by_source(Qp, evalpos)
            Mn = min_mismatch_by_source(Qn, evalpos)
            Mnt = min_mismatch_by_source(Qn, trpos) if len(tr) > 1 else torch.full((len(Qn), 1), 99, dtype=torch.int16)
            for i, d in enumerate(tr):
                sel = torch.from_numpy(owner == i)
                self_col = dss.index(d)
                other_eval = [j for j in range(len(dss)) if j != self_col]
                k_other = torch.ones(int(sel.sum()), dtype=torch.bool)
                if args.no_dedup_cross:
                    pass
                elif other_eval:
                    k_other &= Mp[sel][:, other_eval].min(1).values > mm
                    k_other &= Mn[sel][:, other_eval].min(1).values > mm
                if len(tr) > 1 and not args.no_dedup_cross:
                    k_other &= Mnt[sel][:, [j for j in range(len(tr)) if j != i]].min(1).values > mm
                k = k_other.clone()
                if not args.no_dedup_self:
                    k &= (Mp[sel][:, self_col] > mm) & (Mn[sel][:, self_col] > mm)
                keep[d] = k
                dropped[d] = int((~k).sum())
                self_dropped[d] = int((k_other & ~k).sum())
        for j, d in enumerate(dss):
            te = D[d]["test"]
            te_pos_rows = te.row.values[te.label.values == 1]
            Xte_pos = fetch(te_pos_rows)
            others = [i for i, t_ in enumerate(tr) if t_ != d]
            if others and len(Xte_pos):
                # a test positive is "conserved" when another dataset of the same modification has a training positive
                # within mm mismatches of its 41 nt core (measured before dedup, so the flag is the same in E1 and E1b)
                near = (min_mismatch_by_source(Xte_pos, [trpos[i] for i in others]).min(1).values <= mm).numpy()
                leak[d] = round(100 * float(near.mean()), 2)
                leak_neg[d] = round(100 * float((min_mismatch_by_source(Xte_pos, [trneg[i] for i in others]).min(1).values <= mm).float().mean()), 2)
            else:
                near = np.zeros(len(te_pos_rows), dtype=bool)
                leak[d] = leak_neg[d] = 0.0
            homolog[d] = pd.DataFrame(dict(row=te_pos_rows, homolog_other=near))
        log(f"dedup {mod}: {len(dss)} datasets, dropped {sum(dropped.get(d, 0) for d in tr):,} train pairs "
            f"({sum(self_dropped.get(d, 0) for d in tr):,} only by the own-dataset rule)")
    c = dict(sig=sig, keep=keep, dropped=dropped, self_dropped=self_dropped, leak=leak, leak_neg=leak_neg, homolog=homolog)
    torch.save(c, cache)
    flags = OUT.parent / f"homolog_f{FOLDTAG}.parquet"
    if not flags.exists() and homolog:
        pd.concat([h.assign(ds=d) for d, h in homolog.items()]).to_parquet(flags, index=False)
    log(f"dedup done in {(time.time() - t) / 60:.1f} min")
    return c


if not args.no_dedup:
    c = dedup()
    KEEP, DROPPED, SELF_DROPPED, LEAK, LEAK_NEG, HOMOLOG = c["keep"], c["dropped"], c["self_dropped"], c["leak"], c["leak_neg"], c["homolog"]

# ---- model (07's SharedCNNBiLSTM) ----------------------------------------------------------------------------------
DS_SP = torch.tensor([SPECIES.index(ASSEMBLY[d]) for d in DATASETS_ALL], device=DEVICE)
DS_MOD = torch.tensor([MODS.index(MOD[d]) for d in DATASETS_ALL], device=DEVICE)


class SharedCNNBiLSTM(nn.Module):
    def __init__(self, cfg, n_datasets):
        super().__init__()
        d = cfg["embed_dim"]
        self.tok = nn.Embedding(5, cfg["token_dim"], padding_idx=4)
        self.convs = nn.ModuleList([nn.Conv1d(cfg["token_dim"], cfg["conv_channels"], k, padding=k // 2) for k in cfg["conv_kernels"]])
        self.lstm = nn.LSTM(cfg["conv_channels"] * len(cfg["conv_kernels"]), cfg["lstm_hidden"], num_layers=cfg["lstm_layers"],
                            batch_first=True, bidirectional=True, dropout=cfg["dropout"] if cfg["lstm_layers"] > 1 else 0.0)
        self.attn = nn.Linear(2 * cfg["lstm_hidden"], 1)
        self.drop = nn.Dropout(cfg["dropout"])
        self.readout = [r for r in cfg.get("readout", "attn,centre,max").split(",") if r]
        if "attnmod" in self.readout:      # query from the modification + species embedding, zero-initialised, so
            h2 = 2 * cfg["lstm_hidden"]    # the query starts at 0 and the pooling starts as a plain mean over positions
            self.attn_q, self.attn_k = nn.Linear(d, h2), nn.Linear(h2, h2)
            nn.init.zeros_(self.attn_q.weight); nn.init.zeros_(self.attn_q.bias)
        self.cond = [] if cfg.get("cond", "ds,sp,mod") == "none" else cfg.get("cond", "ds,sp,mod").split(",")
        self.window = cfg.get("window", 0)
        self.proj = nn.Sequential(nn.Linear(2 * len(self.readout) * cfg["lstm_hidden"], d), nn.GELU())
        self.cond_ds = nn.Embedding(n_datasets, d)
        self.cond_sp = nn.Embedding(len(SPECIES), d)
        self.cond_mod = nn.Embedding(len(MODS), d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg["dropout"]))
        self.head_w = nn.Embedding(n_datasets, d)
        self.head_b = nn.Embedding(n_datasets, 1)
        nn.init.normal_(self.head_w.weight, std=d ** -0.5)
        nn.init.zeros_(self.head_b.weight)
        self.film = cfg.get("film", False)
        if self.film:                             # identity at init: scale 1 + 0, shift 0
            c1, c2 = cfg["conv_channels"] * len(cfg["conv_kernels"]), 2 * cfg["lstm_hidden"]
            self.film_conv, self.film_lstm = nn.Linear(d, 2 * c1), nn.Linear(d, 2 * c2)
            for lin in (self.film_conv, self.film_lstm):
                nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        self.hier = cfg.get("hier_head", False)
        if self.hier:                             # a dataset with no training pair falls back to its modification's head
            self.mod_w, self.mod_b = nn.Embedding(len(MODS), d), nn.Embedding(len(MODS), 1)
            nn.init.normal_(self.mod_w.weight, std=d ** -0.5)
            nn.init.zeros_(self.mod_b.weight)
            for e in (self.head_w, self.head_b, self.cond_ds):
                nn.init.zeros_(e.weight)
        self.use_ds_head = not cfg.get("no_head_ds", False)
        self.head_global = cfg.get("head_global", False)
        if self.head_global:                      # third level: one direction shared by every dataset, zero at init
            self.glob_w, self.glob_b = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(1))

    def forward(self, x, ds):
        if self.window and self.window < x.shape[1]:
            c = (x.shape[1] - 1) // 2
            x = x[:, c - self.window // 2:c + self.window // 2 + 1]
        h = self.tok(x).transpose(1, 2)
        h = torch.cat([F.relu(conv(h)) for conv in self.convs], dim=1)
        if self.film:
            c = self.cond_sp(DS_SP[ds]) + self.cond_mod(DS_MOD[ds])
            g, b = self.film_conv(c).chunk(2, -1)
            h = h * (1 + g.unsqueeze(-1)) + b.unsqueeze(-1)
        h = self.drop(h).transpose(1, 2)
        out, _ = self.lstm(h)
        if self.film:
            g, b = self.film_lstm(c).chunk(2, -1)
            out = out * (1 + g.unsqueeze(1)) + b.unsqueeze(1)
        parts = []
        for r in self.readout:
            if r == "attn":
                w = torch.softmax(self.attn(out).squeeze(-1), dim=1)
                parts.append((out * w.unsqueeze(-1)).sum(1))
            elif r == "attnmod":
                q = self.attn_q(self.cond_mod(DS_MOD[ds]) + self.cond_sp(DS_SP[ds]))
                sc = (self.attn_k(out) * q.unsqueeze(1)).sum(-1) / math.sqrt(out.shape[-1])
                w = torch.softmax(sc.float(), dim=1).to(out.dtype)
                parts.append((out * w.unsqueeze(-1)).sum(1))
            elif r == "centre":
                parts.append(out[:, (x.shape[1] - 1) // 2])
            elif r == "max":
                parts.append(out.max(1).values)
        z = self.proj(self.drop(torch.cat(parts, dim=1)))
        if "ds" in self.cond:
            z = z + self.cond_ds(ds)
        if "sp" in self.cond:
            z = z + self.cond_sp(DS_SP[ds])
        if "mod" in self.cond:
            z = z + self.cond_mod(DS_MOD[ds])
        z = self.mlp(z)
        w_head, b_head = self.head_w(ds), self.head_b(ds)
        if not self.use_ds_head:              # the per-dataset level is switched off: no gradient reaches it either
            w_head, b_head = torch.zeros_like(w_head), torch.zeros_like(b_head)
        if self.hier:
            w_head, b_head = w_head + self.mod_w(DS_MOD[ds]), b_head + self.mod_b(DS_MOD[ds])
        if self.head_global:
            w_head, b_head = w_head + self.glob_w, b_head + self.glob_b
        return (z * w_head).sum(-1) + b_head.squeeze(-1)


class S4DConv(nn.Module):
    """One bidirectional diagonal state-space layer, as a long convolution evaluated by FFT.

    A diagonal SSM with state A = a_re + i*a_im (a_re < 0 for stability) and output weights C has the impulse
    response K[l] = 2 Re( sum_n C_n exp(dt * A_n * l) ), which is a length-L kernel computed in closed form --
    no recurrence, no scan, and nothing to install: `torch.fft` is enough. S4D-Lin initialisation (a_re = -1/2,
    a_im = pi * n) is the one the S4D paper reports as matching the full S4 parameterisation.

    Two kernels per channel, one read forwards and one backwards, so the layer sees both directions the way the
    BiLSTM it replaces did. The convolution is done at FFT size 2L and truncated, which is a linear (not
    circular) convolution.

    The kernel is built in float32 outside autocast: it is a sum of complex exponentials over L = 1001 steps and
    in half precision the tail underflows to zero, which silently shortens the receptive field.
    """

    def __init__(self, h, n, dropout):
        super().__init__()
        self.h, self.n = h, n
        log_dt = torch.rand(h) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        self.log_dt = nn.Parameter(log_dt)
        self.log_a_re = nn.Parameter(torch.full((h, n), math.log(0.5)))
        self.a_im = nn.Parameter(math.pi * torch.arange(n).float().repeat(h, 1))
        self.c_fwd = nn.Parameter(torch.randn(h, n, 2) * (0.5 ** 0.5))
        self.c_bwd = nn.Parameter(torch.randn(h, n, 2) * (0.5 ** 0.5))
        self.d = nn.Parameter(torch.ones(h))                       # the skip path, so l=0 is never only the SSM
        self.drop = nn.Dropout(dropout)
        self.out = nn.Conv1d(h, h, 1)

    def kernel(self, L, device):
        dt = torch.exp(self.log_dt).unsqueeze(-1)                  # (h, 1)
        a = -torch.exp(self.log_a_re) + 1j * self.a_im             # (h, n)
        steps = torch.arange(L, device=device, dtype=torch.float32)
        e = torch.exp((dt * a).unsqueeze(-1) * steps)              # (h, n, L)
        c = torch.view_as_complex(torch.stack([self.c_fwd, self.c_bwd]).float())    # (2, h, n)
        return 2.0 * torch.einsum("khn,hnl->khl", c, e).real       # (2, h, L): forward, backward

    @staticmethod
    def fft_len(n):
        """smallest m >= n whose only prime factors are 2, 3, 5 and 7.

        cuFFT has fast radix kernels for those factors and falls back to Bluestein's algorithm otherwise, which
        is several times slower. The obvious padding length for a linear convolution is 2L, and that is exactly
        where this bites: 2*201 = 402 = 2*3*67, 2*501 = 1002 = 2*3*167, 2*1001 = 2002 = 2*7*11*13. Padding a
        little further costs a few percent more points and buys the fast path.
        """
        while True:
            m = n
            for p in (2, 3, 5, 7):
                while m % p == 0:
                    m //= p
            if m == 1:
                return n
            n += 1

    def forward(self, u):                                          # u: (B, h, L)
        L = u.shape[-1]
        M = self.fft_len(2 * L)
        with torch.autocast(device_type="cuda", enabled=False):
            K = torch.fft.rfft(self.kernel(L, u.device), n=M)       # (2, h, M//2+1)
            U = torch.fft.rfft(u.float(), n=M)                      # ONE transform of the data
            # The reverse direction is a cross-correlation, not a second convolution: flipping the input,
            # convolving and flipping back is the same as correlating with the same kernel, and a correlation
            # is conj(K) * U in the frequency domain. So the backward pass costs a multiply, not another rfft
            # of a (B, h, M) tensor. Verified against the previous flip-convolve-flip form.
            Y = torch.fft.irfft(torch.stack([U * K[0], U * K[1].conj()]), n=M)[..., :L]
            y = Y[0] + Y[1] + u.float() * self.d.unsqueeze(-1)
        return self.out(self.drop(F.gelu(y.to(u.dtype))))


class BiMamba(nn.Module):
    """Two selective-SSM passes, one over the sequence and one over its reverse, summed.

    `mamba_ssm`'s own CUDA kernel, not a reimplementation: it is the reference implementation of the selective
    scan and is far better optimised than anything written here. Measured on this machine (RTX PRO 6000,
    torch 2.9.1+cu128, mamba-ssm 2.3.2.post1): perturbing the second half of the input moves the output before
    the centre by 0.00e+00 and after it by 8.57e-01, i.e. the module is strictly causal. A modification site
    sits at the centre of the window and the bases after it matter as much as the ones before, so a single
    pass would throw half the context away -- hence the reversed pass. Weights are not shared between the two
    directions, which is what Vision-Mamba-style bidirectional blocks do.

    This is a COMPARISON ARM, not the model. The default is `--ssm_impl s4d`, the diagonal LTI layer written in
    this file, whose kernel was checked against the recurrence it implements (max |FFT - explicit recurrence| =
    1.1e-05 on a scale of 20.2, i.e. float32 round-off). Mamba differs from it in one way that matters: B, C and
    the timestep are produced from the input at each position, so the dynamics are selective and the layer is no
    longer equivalent to a fixed convolution. Keeping all three behind one flag is deliberate -- the question
    the paper has to answer is whether the encoder matters at all, and three runs answer it.
    """

    def __init__(self, h, n, impl="mamba2"):
        super().__init__()
        from mamba_ssm import Mamba, Mamba2
        cls = Mamba2 if impl == "mamba2" else Mamba
        kw = dict(d_model=h, d_state=n, d_conv=4, expand=2)
        if impl == "mamba2":
            kw["headdim"] = 32 if (2 * h) % 32 == 0 else 16
        self.fwd, self.bwd = cls(**kw), cls(**kw)

    def forward(self, x):                                          # x: (B, L, h)
        return self.fwd(x) + self.bwd(x.flip(1)).flip(1)


class SSMBlock(nn.Module):
    """pre-norm residual block: LayerNorm -> bidirectional SSM -> pointwise GLU -> residual"""

    def __init__(self, h, n, dropout, impl="s4d"):
        super().__init__()
        self.impl = impl
        self.norm = nn.LayerNorm(h)
        self.ssm = S4DConv(h, n, dropout) if impl == "s4d" else BiMamba(h, n, impl)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.GLU(dim=-1), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(h)

    def forward(self, x):                                          # x: (B, L, h)
        y = self.norm(x)
        y = self.ssm(y.transpose(1, 2)).transpose(1, 2) if self.impl == "s4d" else self.drop(self.ssm(y))
        return (x + y) + self.ff(self.norm2(x + y))


class HiRM2(nn.Module):
    """Conv front-end, bidirectional S4D trunk, four-level head, optional prototype dataset level.

    What changed against SharedCNNBiLSTM, and why:

      no conditioning   `cond_ds`/`cond_sp`/`cond_mod` are gone, not merely switched off, so they are not in the
                        checkpoint. A paired ablation put them at -0.0001 (p 0.72) and dropping all three at
                        +0.005 on test/fold_ens, both inside the 0.0050 noise floor. They were a second path for
                        information the head already carries, and the LayerNorm that followed them removed the
                        mean of whatever was added. Species therefore now enters the model in exactly one place:
                        the species level of the head.
      species level     the head was global + modification + dataset, which skips the species main effect and
                        goes straight from a modification to a (species, modification) interaction. It is now
                        global + modification + species + dataset, an ANOVA-style decomposition, each level with
                        its own weight decay so a thin cell is pulled back towards its species and modification.
      prototype level   with `--proto` the learned per-dataset residual is replaced by a prototype term. The
                        prototypes are EMAs of the trunk's own output for the positives and the negatives of a
                        dataset, and a dataset's prototype is shrunk towards its modification's by n / (n +
                        kappa). A pair with no training example at all therefore scores through its
                        modification's prototype by construction rather than by its residual happening to be
                        zero, and a pair that was never trained on needs no new parameter -- which is what makes
                        a zero-shot claim testable rather than accidental.

    The prototypes are buffers, not parameters: no gradient, no weight decay, and they start at zero, so the
    prototype term starts at exactly zero and the model begins life as the linear head.
    """

    wants_labels = True                 # train_model passes y so the prototypes can be updated
    wants_annot = True                  # ... and a, the annotation block, when --annot is given

    def __init__(self, cfg, n_datasets):
        super().__init__()
        d = cfg["embed_dim"]
        h = cfg.get("ssm_hidden", 128)
        self.tok = nn.Embedding(5, cfg["token_dim"], padding_idx=4)
        self.convs = nn.ModuleList([nn.Conv1d(cfg["token_dim"], cfg["conv_channels"], k, padding=k // 2)
                                    for k in cfg["conv_kernels"]])
        self.inp = nn.Conv1d(cfg["conv_channels"] * len(cfg["conv_kernels"]), h, 1)
        self.blocks = nn.ModuleList([SSMBlock(h, cfg.get("ssm_state", 64), cfg["dropout"],
                                              cfg.get("ssm_impl", "s4d"))
                                     for _ in range(cfg.get("ssm_layers", 2))])
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(cfg["dropout"])
        self.readout = [r for r in cfg.get("readout", "centre,max").split(",") if r]
        if any(r not in ("centre", "max", "mean") for r in self.readout):
            raise SystemExit(f"hirm2 readout must be centre/max/mean, got {cfg.get('readout')!r}: --readout "
                             f"defaults to the BiLSTM's 'attn,centre,max' on the command line and overrides the "
                             f"encoder default, so pass --readout centre,max explicitly")
        self.window = cfg.get("window", 0)
        self.proj = nn.Sequential(nn.Linear(len(self.readout) * h, d), nn.GELU())
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg["dropout"]))

        # The annotation block of the design spec (B.3), as a second branch whose output is CONCATENATED to the
        # sequence embedding rather than added to it. Concatenation is what gives the head its say: every level
        # of the head -- global, modification, species, dataset -- gets its own weights over the annotation
        # slots too, so "distance to the stop codon matters for m6A and not for Y" is something the model can
        # represent instead of something it has to average over 16 modifications.
        self.ann_dim = int(cfg.get("annot_dim", 0)) if cfg.get("annot") else 0
        if self.ann_dim:
            nf = int(cfg["annot_features"])
            self.ann = nn.Sequential(nn.Linear(nf, 2 * self.ann_dim), nn.GELU(), nn.Dropout(cfg["dropout"]),
                                     nn.Linear(2 * self.ann_dim, self.ann_dim), nn.GELU())
            self.ann_drop = float(cfg.get("annot_group_dropout", 0.0))
            self.ann_only = bool(cfg.get("annot_only", False))
            self.register_buffer("ann_mu", torch.as_tensor(ANN_MU, dtype=torch.float32))
            self.register_buffer("ann_sd", torch.as_tensor(ANN_SD, dtype=torch.float32))
            block = torch.zeros(nf, dtype=torch.bool)
            block[list(ANN_COLS["block"])] = True          # the groups hidden together: region/ambig/tx/pos/exon
            present = torch.zeros(nf, dtype=torch.bool)
            present[list(ANN_COLS["present_cols"])] = True  # annot_full, annot_gene_only, has_rep_tx
            none_ = torch.zeros(nf, dtype=torch.bool)
            none_[int(ANN_COLS["none_col"])] = True         # annot_none
            self.register_buffer("ann_block", block)
            self.register_buffer("ann_present", present)
            self.register_buffer("ann_none", none_)

            # A per-level MULTIPLICATIVE gate over the 41 standardised features, in the same ANOVA structure as
            # the head: global + modification + species + dataset, each level with the head's own weight decay,
            # so a thin pair's gate is pulled back towards its modification's.
            #
            # Multiplicative on purpose. An additive per-dataset vector concatenated to the representation is
            # absorbed EXACTLY by that dataset's bias -- logit = z.w_z + (s_d.w_s) + b_d, and the middle term is
            # one number per dataset -- so it cannot change the ranking of a positive against its own negatives.
            # That is the arithmetic behind `--cond none` measuring -0.0001 (p 0.72). A gate changes what the
            # branch computes, so it can, and it is the one thing the permutation importances say is needed:
            # `log_dist_jx_any` costs m6A +0.0315 AUPRC but GAINS m1G 0.0478, i.e. the shared branch is being
            # misled by a feature that one modification should simply not read.
            #
            # Gating happens AFTER standardisation, so a closed gate sends the feature to its own mean -- "read
            # this as uninformative" -- rather than to a literal 0, which for several of these columns is a
            # meaningful value.
            self.gate = bool(cfg.get("ann_gate", False))
            if self.gate:
                one = math.log(math.expm1(1.0))        # softplus(one) == 1: the model starts ungated
                self.g_glob = nn.Parameter(torch.full((nf,), one))
                self.g_mod = nn.Embedding(len(MODS), nf)
                self.g_sp = nn.Embedding(len(SPECIES), nf)
                self.g_ds = nn.Embedding(n_datasets, nf)
                for e in (self.g_mod, self.g_sp, self.g_ds):
                    nn.init.zeros_(e.weight)
        d = d + self.ann_dim                               # everything below the readout sees both branches

        # Each level of the head can be switched off, because each is an ablation arm. The modification level
        # carries the normal initialisation and the others are zero-initialised residuals on top of it; with
        # the modification level off, the global level takes over that role and is initialised in its place,
        # so the model never starts with an all-zero projection and a dead gradient.
        self.use_glob = not cfg.get("no_head_glob", False)
        self.use_mod = not cfg.get("no_head_mod", False)
        self.glob_w, self.glob_b = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(1))
        self.mod_w, self.mod_b = nn.Embedding(len(MODS), d), nn.Embedding(len(MODS), 1)
        nn.init.normal_(self.mod_w.weight, std=d ** -0.5)
        nn.init.zeros_(self.mod_b.weight)
        if not self.use_mod and self.use_glob:
            nn.init.normal_(self.glob_w, std=d ** -0.5)
        self.use_sp = not cfg.get("no_head_sp", False)
        self.sp_w, self.sp_b = nn.Embedding(len(SPECIES), d), nn.Embedding(len(SPECIES), 1)
        nn.init.zeros_(self.sp_w.weight); nn.init.zeros_(self.sp_b.weight)

        self.proto = cfg.get("proto", False)
        self.use_ds_head = not cfg.get("no_head_ds", False) and not self.proto
        if self.use_ds_head:
            self.head_w, self.head_b = nn.Embedding(n_datasets, d), nn.Embedding(n_datasets, 1)
            nn.init.zeros_(self.head_w.weight); nn.init.zeros_(self.head_b.weight)
            if not self.use_mod and not self.use_glob and not self.use_sp:
                # reviewer control (2026-11-16): shared encoder + one ORDINARY output head per pair. With no
                # parent component the pair head is the whole head, so it gets the usual random initialisation
                # instead of the zero start of a residual. Only this flag combination reaches this line.
                nn.init.normal_(self.head_w.weight, std=d ** -0.5)
        if self.proto:
            self.m_proto = cfg.get("proto_momentum", 0.99)
            self.kappa = cfg.get("proto_kappa", 256.0)
            self.proto_scale = nn.Parameter(torch.zeros(1))        # softplus(0) = 0.693, and the term is 0 at init
            for name, size in (("ds", n_datasets), ("mod", len(MODS))):
                self.register_buffer(f"p_pos_{name}", torch.zeros(size, d))
                self.register_buffer(f"p_neg_{name}", torch.zeros(size, d))
            self.register_buffer("n_pairs_ds", torch.zeros(n_datasets))

    def annot(self, a, ds=None):
        """raw annotation features -> the branch's embedding, with the whole block hidden now and then.

        Hiding writes the encoding a site with no annotation at all carries (every annotation slot zero,
        `annot_none` set), so the first linear layer learns one offset that covers both cases -- the spec's
        "missing = learned embedding, not 0" (B.6), without a second token to keep in step with it.
        """
        if self.training and self.ann_drop > 0:
            m = torch.rand(a.shape[0], 1, device=a.device) < self.ann_drop
            a = torch.where(m & self.ann_block, torch.zeros_like(a), a)
            a = torch.where(m & self.ann_present, torch.zeros_like(a), a)
            a = torch.where(m & self.ann_none, torch.ones_like(a), a)
        z = (a - self.ann_mu) / self.ann_sd
        if self.gate:
            if ds is None:
                raise SystemExit("the gated annotation branch needs the dataset index of each row")
            z = z * self.gate_of(ds)
        return self.ann(z)

    def gate_of(self, ds):
        """the 41 gate values each row reads its features through"""
        return F.softplus(self.g_glob + self.g_mod(DS_MOD[ds]) + self.g_sp(DS_SP[ds]) + self.g_ds(ds))

    def gate_l1(self):
        """mean gate over the (dataset, modification, species) triples that exist, for --ann_gate_l1"""
        if not (self.ann_dim and self.gate):
            return None
        ds = torch.arange(self.g_ds.num_embeddings, device=self.g_glob.device)
        return self.gate_of(ds).abs().mean()

    def embed(self, x):
        if self.window and self.window < x.shape[1]:
            c = (x.shape[1] - 1) // 2
            x = x[:, c - self.window // 2:c + self.window // 2 + 1]
        h = self.tok(x).transpose(1, 2)
        h = self.inp(torch.cat([F.relu(conv(h)) for conv in self.convs], dim=1))
        h = self.drop(h).transpose(1, 2)
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        parts = []
        for r in self.readout:
            if r == "centre":
                parts.append(h[:, (h.shape[1] - 1) // 2])
            elif r == "max":
                parts.append(h.max(1).values)
            elif r == "mean":
                parts.append(h.mean(1))
        return self.mlp(self.proj(self.drop(torch.cat(parts, dim=1))))

    def represent(self, x, a=None, ds=None):
        """the vector the head scores: the sequence embedding, with the annotation branch concatenated"""
        z = self.embed(x)
        if not self.ann_dim:
            return z
        if a is None:
            raise SystemExit("this model was trained with --annot: its annotation features must be passed too")
        if self.ann_only:
            z = torch.zeros_like(z)
        return torch.cat([z, self.annot(a, ds)], dim=-1)

    @torch.no_grad()
    def _update_protos(self, z, ds, y):
        z = z.detach().float()
        mod = DS_MOD[ds]
        m = self.m_proto
        for key, idx in (("ds", ds), ("mod", mod)):
            for tag, mask in (("pos", y > 0.5), ("neg", y <= 0.5)):
                if not mask.any():
                    continue
                buf = getattr(self, f"p_{tag}_{key}")
                i, v = idx[mask], z[mask]
                acc = torch.zeros_like(buf).index_add_(0, i, v)
                cnt = torch.zeros(len(buf), device=z.device).index_add_(0, i, torch.ones(len(i), device=z.device))
                hit = cnt > 0
                buf[hit] = m * buf[hit] + (1 - m) * (acc[hit] / cnt[hit].unsqueeze(-1))

    def set_pair_counts(self, counts):
        """how many training pairs each dataset actually has, set once from build_train.

        A no-op without `--proto`: `n_pairs_ds` is only registered when the prototype level exists, while this
        method is on the class either way, so `train_model`'s `hasattr` check passed for every head variant and
        the three non-prototype arms died on a missing buffer. That is why the first head block scored only the
        two prototype arms and never compared them against a learned per-dataset residual at all.

        This is the shrinkage weight's denominator and it must be a property of the data, not of the schedule:
        counting rows as they go past would make every dataset's weight approach 1 after a few epochs and the
        graded fallback would quietly stop existing -- only a dataset with literally zero pairs would still get
        its modification's prototype.
        """
        if not self.proto:
            return
        self.n_pairs_ds.copy_(torch.as_tensor(counts, dtype=torch.float32, device=self.n_pairs_ds.device))

    def _proto_term(self, z, ds):
        mod = DS_MOD[ds]
        n = self.n_pairs_ds[ds].unsqueeze(-1)
        a = n / (n + self.kappa)                                   # 0 for a dataset with no training example
        out = []
        for tag in ("pos", "neg"):
            p = a * getattr(self, f"p_{tag}_ds")[ds] + (1 - a) * getattr(self, f"p_{tag}_mod")[mod]
            out.append(F.cosine_similarity(z.float(), p, dim=-1, eps=1e-6))
        return F.softplus(self.proto_scale) * (out[0] - out[1])

    def forward(self, x, ds, y=None, a=None):
        z = self.represent(x, a, ds)
        if self.proto and self.training and y is not None:
            self._update_protos(z, ds, y)
        return self.score(z, ds)

    def score(self, z, ds):
        """the four-level head, on a representation the caller already has.

        Split out of `forward` so --annot_perm can run the sequence encoder ONCE per pair and then re-score
        thousands of permutations of the annotation block. That is exact, not an approximation: the two
        branches are concatenated and never interact before this point, so `z`'s sequence half does not
        depend on `a`.
        """
        mod = DS_MOD[ds]
        w = torch.zeros(len(ds), self.glob_w.shape[0], device=ds.device, dtype=self.glob_w.dtype)
        b = torch.zeros(len(ds), 1, device=ds.device, dtype=self.glob_b.dtype)
        if self.use_glob:
            w, b = w + self.glob_w.unsqueeze(0), b + self.glob_b.unsqueeze(0)
        if self.use_mod:
            w, b = w + self.mod_w(mod), b + self.mod_b(mod)
        if self.use_sp:
            w, b = w + self.sp_w(DS_SP[ds]), b + self.sp_b(DS_SP[ds])
        if self.use_ds_head:
            w, b = w + self.head_w(ds), b + self.head_b(ds)
        logit = (z * w).sum(-1) + b.squeeze(-1)
        if self.proto:
            logit = logit + self._proto_term(z, ds).to(logit.dtype)
        return logit


class PairNet(nn.Module):
    """05's PairNet; the offset-from-centre table covers the whole window (L rows instead of 501)."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        d = cfg["embed_dim"]
        self.tok = nn.Embedding(5, d, padding_idx=4)
        self.pos = nn.Embedding(L, d)
        self.convs = nn.ModuleList([nn.Conv1d(d, d, k, padding=k // 2) for k in cfg["conv_kernels"]])
        self.mix = nn.Linear(d * len(cfg["conv_kernels"]), d)
        layer = nn.TransformerEncoderLayer(d, cfg["heads"], cfg["ff_dim"], cfg["dropout"], activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.cond_ds = nn.Embedding(n_datasets, 2 * d)
        self.cond_sp = nn.Embedding(len(SPECIES), 2 * d)
        self.cond_mod = nn.Embedding(len(MODS), 2 * d)
        self.mlp = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg["dropout"]))
        self.head_w = nn.Embedding(n_datasets, d)
        self.head_b = nn.Embedding(n_datasets, 1)
        nn.init.normal_(self.head_w.weight, std=d ** -0.5)
        nn.init.zeros_(self.head_b.weight)
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, x, ds):
        n = x.shape[1]
        c = (n - 1) // 2
        h = self.tok(x) + self.pos(torch.arange(n, device=x.device) - c + (L - 1) // 2)
        hc = h.transpose(1, 2)
        h = h + self.mix(torch.cat([F.gelu(conv(hc)) for conv in self.convs], dim=1).transpose(1, 2))
        h = self.norm(self.encoder(self.drop(h)))
        centre = h[:, c]
        w = torch.softmax((self.k(h) * self.q(centre).unsqueeze(1)).sum(-1) / math.sqrt(h.shape[-1]), dim=1)
        pooled = (h * w.unsqueeze(-1)).sum(1)
        z = torch.cat([centre, pooled], dim=1) + self.cond_ds(ds) + self.cond_sp(DS_SP[ds]) + self.cond_mod(DS_MOD[ds])
        z = self.mlp(z)
        return (z * self.head_w(ds)).sum(-1) + self.head_b(ds).squeeze(-1)


class ConvBlock(nn.Module):
    def __init__(self, d, k, dilation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=dilation * (k - 1) // 2, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        return h + self.drop(F.gelu(self.conv(F.layer_norm(h.transpose(1, 2), h.shape[1:2]).transpose(1, 2))))


class GatedNet(nn.Module):
    """06's GatedNet: k=7 motif branch and dilated context branch, mixed by a gate from the modification and species."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        d = cfg["embed_dim"]
        self.branches, self.use_gate = cfg["branches"], cfg["gate"]
        self.tok = nn.Embedding(5, d, padding_idx=4)
        self.motif = nn.Sequential(*[ConvBlock(d, k, 1, cfg["dropout"]) for k in cfg["motif_kernels"]])
        self.context = nn.Sequential(*[ConvBlock(d, cfg["context_kernel"], dil, cfg["dropout"]) for dil in cfg["context_dilations"]])
        self.cond_ds = nn.Embedding(n_datasets, d)
        self.cond_sp = nn.Embedding(len(SPECIES), d)
        self.cond_mod = nn.Embedding(len(MODS), d)
        self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.merge = nn.Linear(2 * d, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg["dropout"]))
        self.head_w = nn.Embedding(n_datasets, d)
        self.head_b = nn.Embedding(n_datasets, 1)
        nn.init.normal_(self.head_w.weight, std=d ** -0.5)
        nn.init.zeros_(self.head_b.weight)

    def gate_value(self, ds):
        return torch.sigmoid(self.gate(torch.cat([self.cond_mod(DS_MOD[ds]), self.cond_sp(DS_SP[ds])], dim=-1)))

    def forward(self, x, ds):
        c = (x.shape[1] - 1) // 2
        h = self.tok(x).transpose(1, 2)
        hm = self.motif(h).transpose(1, 2)[:, c] if self.branches != "context" else None
        hc = self.context(h).transpose(1, 2)[:, c] if self.branches != "motif" else None
        if self.branches == "motif":
            z = hm
        elif self.branches == "context":
            z = hc
        elif self.use_gate:
            g = self.gate_value(ds)
            z = g * hm + (1 - g) * hc
        else:
            z = self.merge(torch.cat([hm, hc], dim=-1))
        z = self.mlp(z + self.cond_ds(ds) + self.cond_sp(DS_SP[ds]) + self.cond_mod(DS_MOD[ds]))
        return (z * self.head_w(ds)).sum(-1) + self.head_b(ds).squeeze(-1)


class RnaFmHead(nn.Module):
    """PanRM's readout on frozen RNA-FM features (centre state + mean, 1280): projection, dataset / species /
    modification embeddings, MLP, per-dataset linear head: SharedCNNBiLSTM from its pooled vector on."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        d = cfg["embed_dim"]
        self.norm = nn.LayerNorm(cfg["feat_dim"])
        self.drop = nn.Dropout(cfg["dropout"])
        self.proj = nn.Sequential(nn.Linear(cfg["feat_dim"], d), nn.GELU())
        self.cond_ds = nn.Embedding(n_datasets, d)
        self.cond_sp = nn.Embedding(len(SPECIES), d)
        self.cond_mod = nn.Embedding(len(MODS), d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg["dropout"]))
        self.head_w = nn.Embedding(n_datasets, d)
        self.head_b = nn.Embedding(n_datasets, 1)
        nn.init.normal_(self.head_w.weight, std=d ** -0.5)
        nn.init.zeros_(self.head_b.weight)
        self.hier = cfg.get("hier_head", False)
        if self.hier:                             # as SharedCNNBiLSTM: modification head + per-dataset residual at zero
            self.mod_w, self.mod_b = nn.Embedding(len(MODS), d), nn.Embedding(len(MODS), 1)
            nn.init.normal_(self.mod_w.weight, std=d ** -0.5)
            nn.init.zeros_(self.mod_b.weight)
            for e in (self.head_w, self.head_b, self.cond_ds):
                nn.init.zeros_(e.weight)

    def forward(self, x, ds):
        z = self.proj(self.drop(self.norm(x))) + self.cond_ds(ds) + self.cond_sp(DS_SP[ds]) + self.cond_mod(DS_MOD[ds])
        z = self.mlp(z)
        w_head, b_head = self.head_w(ds), self.head_b(ds)
        if self.hier:
            w_head, b_head = w_head + self.mod_w(DS_MOD[ds]), b_head + self.mod_b(DS_MOD[ds])
        return (z * w_head).sum(-1) + b_head.squeeze(-1)


class RnaFmFinetune(nn.Module):
    """RNA-FM initialised from multimolecule/rnafm and trained end to end, read out like RnaFmHead (centre + mean)."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        import rnafm
        self._tokenize = rnafm.tokenize
        self.fm = rnafm.load("cpu")
        self.head = RnaFmHead(cfg, n_datasets)

    def forward(self, x, ds):
        h = self.fm(self._tokenize(x))[:, 1:-1]
        return self.head(torch.cat([h[:, (h.shape[1] - 1) // 2], h.mean(1)], 1), ds)


class FmFinetune(nn.Module):
    """SpliceBERT or HyenaDNA (fm_models.py adapters) trained end to end from their pretrained weights, read out like
    their frozen features (centre + mean; HyenaDNA also the reverse-complement centre) into RnaFmHead, as RnaFmFinetune."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        import fm_models
        self.kind = args.encoder.removesuffix("_ft")
        self.adapter = fm_models.get(self.kind)
        self.fm = self.adapter.m.float().train()
        self.head = RnaFmHead(cfg, n_datasets)

    def forward(self, x, ds):
        c = (x.shape[1] - 1) // 2
        if self.kind == "splicebert":
            h = self.fm.bert(input_ids=self.adapter.tokens(x)).last_hidden_state[:, 1:-1]
            f = torch.cat([h[:, c], h.mean(1)], 1)
        else:
            fwd = self.fm.hyena(self.adapter.tokens(x)).last_hidden_state[:, :-1]
            rc = fm_models_complement(x)
            rev = self.fm.hyena(self.adapter.tokens(rc)).last_hidden_state[:, :-1]
            f = torch.cat([fwd[:, c], rev[:, x.shape[1] - 1 - c], fwd.mean(1)], 1)
        return self.head(f.float(), ds)


def fm_models_complement(x):
    import fm_models
    return fm_models.COMPLEMENT.to(x.device)[x.long().clamp(max=4)].flip(1)


class EvoRMD(nn.Module):
    """EvoRMD (Gardeina/EvoRMD, Script/embedding.py + model.py) on our binary task. RNA-FM t12 on the central
    evormd_window nt (+ <cls>/<eos>); every token's 640-d state is concatenated with a 128-d metadata vector and a 32-d
    species vector (both frozen random projections, as in the paper; organ / cell / localisation are unknown here, so the
    metadata vector is the constant 'unknown' code); a linear attention scores each token, softmax over the window, the
    weighted sum (800-d) goes to the paper's MLP (800-256-128-out). Only change: the 11-way modification softmax becomes
    one logit per dataset (we score is-this-site-modified, with negatives), picked by the dataset index."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        import rnafm
        self._tokenize = rnafm.tokenize
        self.fm = rnafm.load("cpu")
        self.win = cfg["evormd_window"]
        d = 640 + cfg["meta_dim"] + cfg["species_dim"]
        g = torch.Generator().manual_seed(0)
        self.register_buffer("meta_unknown", torch.randn(cfg["meta_dim"], generator=g) * cfg["meta_dim"] ** -0.5)
        self.register_buffer("species_code", torch.randn(len(SPECIES), cfg["species_dim"], generator=g) * cfg["species_dim"] ** -0.5)
        self.attention = nn.Linear(d, 1)
        depth = cfg["evormd_mlp_depth"]
        dims = [d] + [256, 128][:depth - 1]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(dims[-1], n_datasets)

    def forward(self, x, ds):
        c, h = (x.shape[1] - 1) // 2, self.win // 2
        tok = self.fm(self._tokenize(x[:, c - h:c + h + 1]))                         # (B, win + 2, 640)
        b, n, _ = tok.shape
        meta = self.meta_unknown.to(tok.dtype).expand(b, n, -1)
        sp = self.species_code[DS_SP[ds]].to(tok.dtype).unsqueeze(1).expand(b, n, -1)
        z = torch.cat([tok, meta, sp], -1)
        w = torch.softmax(self.attention(z).squeeze(-1).float(), dim=-1).to(z.dtype)
        pooled = torch.bmm(w.unsqueeze(1), z).squeeze(1)
        return self.out(self.mlp(pooled)).gather(1, ds.unsqueeze(1)).squeeze(1)


class RnaModX(nn.Module):
    """RNA-ModX's best model (shashivish/RNA-ModX, weights model/h*_model.pth; the repo has no licence, so written from the
    paper and the saved layer shapes): the central 101 nt as 99 overlapping 3-mers (64 + 1 for any 3-mer with N), learned
    64-d embedding, 3-layer unidirectional LSTM 256, last time step, linear -> one logit. One model per dataset (--share none)."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        self.win = cfg["window"]
        self.emb = nn.Embedding(65, cfg["embed_dim"])
        self.lstm = nn.LSTM(cfg["embed_dim"], cfg["hidden"], num_layers=cfg["layers"], batch_first=True)
        self.out = nn.Linear(cfg["hidden"], 1)

    def forward(self, x, ds):
        c, h = (x.shape[1] - 1) // 2, self.win // 2
        w = x[:, c - h:c + h + 1].long()
        bad = (w > 3)
        k = 16 * w[:, :-2] + 4 * w[:, 1:-1] + w[:, 2:]
        k = torch.where(bad[:, :-2] | bad[:, 1:-1] | bad[:, 2:], torch.full_like(k, 64), k)
        out, _ = self.lstm(self.emb(k))
        return self.out(out[:, -1]).squeeze(-1)


class YModPred(nn.Module):
    """YModPred (aochunyan123/YModPred, MIT; model/YModPred.py) on the central 601 nt: tokens [CLS]=1, A/T/C/G=4-7 (their
    residue2idx), N -> padding 0 (masked; they have no N token); embedding 32 + sinusoidal positions (dropout 0.2);
    convolutional modulation (LN, 1x1 conv -> GELU -> depthwise k=3, times a 1x1 value conv, 1x1 projection) and a conv
    MLP, each with dropout 0.2 and residual + shared LayerNorm; one Transformer layer (4 heads, d_k = d_v = 32, ReLU FFN
    128, post-LN after attention only, as in their code); masked mean over the bases; Linear 32-16, BatchNorm, ReLU,
    Dropout 0.5, and one logit instead of their 2-way softmax. One model per dataset (--share none)."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        d, ff, self.H, self.dk = cfg["d_model"], cfg["d_ff"], cfg["heads"], cfg["d_k"]
        self.win = cfg["window"]
        self.register_buffer("tok_map", torch.tensor([4, 6, 7, 5, 0]))     # our A C G T N -> their A C G T, N -> pad
        self.emb = nn.Embedding(8, d)
        pos = torch.arange(2000).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe = torch.zeros(2000, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.drop_pe, self.drop = nn.Dropout(cfg["dropout"]), nn.Dropout(cfg["dropout"])
        self.cm_norm = nn.LayerNorm(d)
        self.cm_a = nn.Sequential(nn.Conv1d(d, d, 1), nn.GELU(), nn.Conv1d(d, d, 3, padding=1, groups=d))
        self.cm_v, self.cm_proj = nn.Conv1d(d, d, 1), nn.Conv1d(d, d, 1)
        self.mlp_norm = nn.LayerNorm(d)
        self.mlp_fc1, self.mlp_pos, self.mlp_fc2 = nn.Conv1d(d, ff, 1), nn.Conv1d(ff, ff, 3, padding=1, groups=ff), nn.Conv1d(ff, d, 1)
        self.norm = nn.LayerNorm(d)
        self.wq, self.wk, self.wv = (nn.Linear(d, self.dk * self.H) for _ in range(3))
        self.att_out, self.att_norm = nn.Linear(self.dk * self.H, d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.head = nn.Sequential(nn.Linear(d, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 1))

    def forward(self, x, ds):
        c, h = (x.shape[1] - 1) // 2, self.win // 2
        ids = self.tok_map[x[:, c - h:c + h + 1].long().clamp(max=4)]
        ids = torch.cat([torch.ones_like(ids[:, :1]), ids], 1)                  # [CLS]
        keep = ids != 0
        e = self.drop_pe(self.emb(ids) + self.pe[:ids.shape[1]])
        y = self.cm_norm(e).transpose(1, 2)
        a = self.cm_proj(self.cm_a(y) * self.cm_v(y)).transpose(1, 2)
        z = self.norm(e + self.drop(a))
        y = F.gelu(self.mlp_fc1(self.mlp_norm(z).transpose(1, 2)))
        y = self.mlp_fc2(y + F.gelu(self.mlp_pos(y))).transpose(1, 2)
        z = self.norm(z + self.drop(y))
        b, n, _ = z.shape
        q, k, v = (f(z).view(b, n, self.H, self.dk).transpose(1, 2) for f in (self.wq, self.wk, self.wv))
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        z = self.att_norm(self.att_out(att.transpose(1, 2).reshape(b, n, -1)) + z)
        z = self.ffn(z)[:, 1:]
        m = keep[:, 1:].unsqueeze(-1).to(z.dtype)
        pooled = (z * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def w2v_table():
    """MultiRM's frozen 3-mer Word2Vec, in the 0..63 order kmer3() codes: AAA, AAC, ... TTT."""
    import itertools
    import pickle
    if not args.w2v:
        raise SystemExit(f"--encoder {args.encoder} needs --w2v assets/embeddings_12RM.pkl: without it the published "
                         "embedding is silently replaced by a trainable one, which is a different model")
    d = pickle.load(open(args.w2v, "rb"))
    return torch.from_numpy(np.stack([d["".join(k)] for k in itertools.product("ACGT", repeat=3)]).astype(np.float32))


def trimer(x, length):
    """central `length` nt as overlapping 3-mer codes 0..63, N read as T -- the same mapping as baselines.py's kmer3(),
    so the shared-trunk run and the per-dataset run of the same method see identical inputs."""
    c, h = (x.shape[1] - 1) // 2, (length - 1) // 2
    b = x[:, c - h:c + h + 1].long().clamp(max=3)
    return 16 * b[:, :-2] + 4 * b[:, 1:-1] + b[:, 2:]


class CnnBase(nn.Module):
    """The DeepM6ASeq-style two-layer CNN that `baselines.py --models cnn` trains as 88 independent models, with
    PanRM's sharing instead of its single output unit: embedding 16 (N as padding), Conv1d 256 k=10 and Conv1d 128
    k=5 each with BatchNorm, ReLU and dropout, then max and mean over positions -- byte for byte the layers of
    `CNNBaseline`, only `nn.Linear(64, 1)` becomes one unit per dataset. Registered as `cnnbase`, not `cnn`, so its
    runs and its cv directory cannot collide with the baselines.py row of the same architecture."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        self.win = cfg["window"]
        d = cfg["embed_dim"]
        self.embed = nn.Embedding(5, d, padding_idx=4)
        self.net = nn.Sequential(nn.Conv1d(d, 256, 10, padding=5), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                                 nn.Conv1d(256, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(cfg["dropout"]))
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(64, n_datasets))

    def forward(self, x, ds):
        if self.win and self.win < x.shape[1]:
            c = (x.shape[1] - 1) // 2
            x = x[:, c - self.win // 2:c + self.win // 2 + 1]
        h = self.net(self.embed(x).transpose(1, 2))
        z = torch.cat([h.max(2).values, h.mean(2)], dim=1)
        return self.head(z).gather(1, ds.unsqueeze(1)).squeeze(1)


class MultiRM(nn.Module):
    """MultiRM (Song et al. 2021) with PanRM's sharing instead of its own output layer: baselines.py runs this encoder
    as 88 independent binary models, which confounds the encoder with the regime, because PanRM's headline result IS
    the sharing. Frozen 3-mer Word2Vec, BiLSTM 256 and Bahdanau attention are unchanged and the 51 nt window is
    theirs; only the single output unit becomes one unit per dataset, picked by the dataset index, exactly as EvoRMD
    does. The paper's own 12-way multi-label head cannot be used here: a SubRNAMod row comes from one
    (species, modification) assay, so it carries one known label out of sixteen, not twelve co-observed ones."""

    def __init__(self, cfg, n_datasets):
        super().__init__()
        self.win = cfg["window"]
        self.embed = nn.Embedding.from_pretrained(w2v_table(), freeze=True)
        self.lstm = nn.LSTM(300, cfg["lstm_hidden"], batch_first=True, bidirectional=True)
        self.W1 = nn.Linear(2 * cfg["lstm_hidden"], cfg["attn_hidden"])
        self.W2 = nn.Linear(2 * cfg["lstm_hidden"], cfg["attn_hidden"])
        self.V = nn.Linear(cfg["attn_hidden"], 1)
        self.fc = nn.Sequential(nn.Linear(2 * cfg["lstm_hidden"], 128), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                                nn.Linear(128, n_datasets))

    def forward(self, x, ds):
        out, (hn, _) = self.lstm(self.embed(trimer(x, self.win)))
        query = torch.cat([hn[0], hn[1]], dim=1).unsqueeze(1)          # per-sample concat of both final states
        w = torch.softmax(self.V(torch.tanh(self.W1(out) + self.W2(query))), dim=1)
        return self.fc((out * w).sum(1)).gather(1, ds.unsqueeze(1)).squeeze(1)


class TransRNAm(nn.Module):
    """TransRNAm (Wang et al. 2023) with PanRM's sharing, as MultiRM above: the same frozen Word2Vec, sinusoidal
    positions, 6-head self-attention, mean pool, Linear 512 and the CNN branch, at its native 601 nt; one output unit
    per dataset instead of one. The double LayerNorm is theirs."""

    def __init__(self, cfg, n_datasets, max_len=1000):
        super().__init__()
        d = 300
        self.win = cfg["window"]
        self.embed = nn.Embedding.from_pretrained(w2v_table(), freeze=True)
        pe = torch.zeros(max_len, d)
        position = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.pos_drop = nn.Dropout(cfg["pos_dropout"])
        self.attn = nn.MultiheadAttention(d, cfg["heads"], dropout=cfg["attn_dropout"], batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, cfg["proj_dim"])
        nn.init.uniform_(self.proj.weight, -0.1, 0.1)
        nn.init.zeros_(self.proj.bias)
        n = (cfg["proj_dim"] - 7) // 2 + 1
        n = (n - 2) // 2 + 1
        n = (n - 2) // 2 + 1
        self.cnn = nn.Sequential(nn.Conv1d(1, 8, 7, stride=2), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Conv1d(8, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),
                                 nn.Conv1d(32, 128, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Flatten(), nn.Linear(128 * n, 256), nn.ReLU(), nn.Dropout(cfg["dropout"]))
        self.fc = nn.Sequential(nn.Linear(cfg["proj_dim"] + 256, 128), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                                nn.Linear(128, n_datasets))

    def forward(self, x, ds):
        e = self.embed(trimer(x, self.win))
        e = self.pos_drop(e + self.pe[:, :e.shape[1]].to(e.dtype))
        a, _ = self.attn(e, e, e, need_weights=False)
        h = self.norm(self.norm(a + e))
        z = self.proj(h.mean(1))
        return self.fc(torch.cat([z, self.cnn(z.unsqueeze(1))], dim=1)).gather(1, ds.unsqueeze(1)).squeeze(1)


ENCODER_PARTS = {"tok", "convs", "lstm", "attn", "attn_q", "attn_k", "proj"}


def build_model():
    cls = dict(cnnbilstm=SharedCNNBiLSTM, hirm2=HiRM2, pairnet=PairNet, gatednet=GatedNet, rnafm=RnaFmHead, rnafm_ft=RnaFmFinetune, splicebert_ft=FmFinetune, hyenadna_ft=FmFinetune, evormd=EvoRMD, rnamodx=RnaModX, ymodpred=YModPred, multirm=MultiRM, transrnam=TransRNAm, cnnbase=CnnBase,
               **{k: RnaFmHead for k in ("splicebert", "hyenadna", "dnabert2", "ntv3")})[args.encoder]
    return cls(CFG, len(DATASETS_ALL))


# ---- training ------------------------------------------------------------------------------------------------------
def run(model, x, ds, a=None, y=None):
    """call the model with whatever it asks for: labels for the prototypes, annotation features for the branch"""
    kw = {}
    if getattr(model, "wants_labels", False) and y is not None:
        kw["y"] = y
    if getattr(model, "wants_annot", False) and a is not None:
        kw["a"] = a
    return model(x, ds, **kw)


def predict(model, X_, j, bs, A_=None):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
        for i in range(0, len(X_), bs):
            xb = as_input(X_[i:i + bs].to(DEVICE, non_blocking=True))
            ab = None if A_ is None else A_[i:i + bs].to(DEVICE, non_blocking=True)
            dsb = torch.full((len(xb),), j, device=DEVICE, dtype=torch.long)
            out.append(torch.sigmoid(run(model, xb, dsb, ab)).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = 0 < y.sum() < len(y)
    return dict(auroc=roc_auc_score(y, p) if both else np.nan, auprc=average_precision_score(y, p) if both else np.nan,
                acc=(tp + tn) / max(len(y), 1), sn=tp / max(tp + fn, 1), sp=tn / max(tn + fp, 1), precision=tp / max(tp + fp, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1), mcc=matthews_corrcoef(y, pred) if both else np.nan, n=int(len(y)), pos=int(y.sum()))


def best_threshold(y, p, min_per_class=50):
    if int(y.sum()) < min_per_class or int(len(y) - y.sum()) < min_per_class:
        return 0.5
    grid = np.linspace(0.1, 0.9, 81)
    return float(grid[np.argmax([matthews_corrcoef(y, (p >= t).astype(int)) for t in grid])])


def build_train(train_names):
    pos, neg, dsid, ranges, off, tpos, tneg = [], [], [], {}, 0, [], []
    apos, aneg = [], []
    for d in train_names:
        pp, nn_ = D[d]["pos"], D[d]["neg"]
        ap, an = D[d].get("apos"), D[d].get("aneg")
        tp, tn = D[d].get("tpos"), D[d].get("tneg")
        if d in KEEP and KEEP[d] is not None:
            pp, nn_ = pp[KEEP[d]], nn_[KEEP[d]]
            if ap is not None:
                ap, an = ap[KEEP[d]], an[KEEP[d]]
            if tp is not None:
                tp, tn = tp[KEEP[d]], tn[KEEP[d]]
        k = len(pp)
        ranges[d] = (off, off + k)
        off += k
        pos.append(pp); neg.append(nn_); dsid.append(np.full(k, DS_INDEX[d], dtype=np.int64))
        if ap is not None:
            apos.append(ap); aneg.append(an)
        tpos.append(tp if tp is not None else torch.full((k,), float("nan")))
        tneg.append(tn if tn is not None else torch.full((k,), float("nan")))
    T = dict(pos=torch.cat(pos).to(DEVICE), neg=torch.cat(neg).to(DEVICE), dsid=torch.from_numpy(np.concatenate(dsid)).to(DEVICE), ranges=ranges)
    if apos:
        T["apos"], T["aneg"] = torch.cat(apos).to(DEVICE), torch.cat(aneg).to(DEVICE)
    if TEACHER is not None:
        T["teacher"] = torch.cat([torch.cat(tpos), torch.cat(tneg)]).to(DEVICE)       # [pos members | neg members]
        T["n"] = len(T["pos"])
    return T


def temp_counts(sizes, budget):
    """pairs per dataset: share ~ n^alpha, at most max_repeat * n (water-filling: the excess goes to the others)"""
    n = np.array(sizes, float)
    k, free = np.zeros_like(n), n > 0
    while free.any() and budget > 0.5:
        w = np.where(free, n ** args.alpha, 0.0)
        want = budget * w / w.sum()
        hit = free & (want >= args.max_repeat * n)
        if not hit.any():
            k[free] += want[free]
            break
        k[hit] = args.max_repeat * n[hit]
        budget -= k[hit].sum()
        free &= ~hit
    return np.maximum(np.rint(k), (n > 0).astype(float)).astype(int)


def epoch_index(T, rng, ep=10 ** 9):
    cap = args.max_pairs_per_dataset if len(T["ranges"]) > 1 else 10 ** 9
    items = [(d, a, b) for d, (a, b) in T["ranges"].items() if b > a]
    if ep <= args.stage1_epochs:
        items = [(d, a, b) for d, a, b in items if b - a >= args.stage1_min_pairs]
    if args.sampling == "temp" and len(items) > 1:
        sizes = [b - a for _, a, b in items]
        budget = sum(max(min(n, cap), args.min_pairs_per_dataset) for n in sizes)
        sel = [a + (rng.permutation(b - a)[:k] if k <= b - a else rng.choice(b - a, k))
               for (_, a, b), k in zip(items, temp_counts(sizes, budget))]
        items = []
    else:
        sel = []
    for d, a, b in items:
        n = b - a
        k = min(n, cap)
        s = a + rng.permutation(n)[:k]
        if k < args.min_pairs_per_dataset and len(T["ranges"]) > 1:
            s = np.concatenate([s, a + rng.choice(n, args.min_pairs_per_dataset - k)])
        sel.append(s)
    sel = np.concatenate(sel)
    rng.shuffle(sel)
    if len(sel) < args.min_steps_per_epoch * args.batch_pairs:
        sel = rng.choice(sel, args.min_steps_per_epoch * args.batch_pairs)
    return sel


def newton_schulz(G, steps=5):
    """approximately orthogonalise G (Muon's quintic Newton-Schulz iteration)"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float() / (G.norm() + 1e-7)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    """Muon (Jordan et al. 2024) for groups with muon=True (matrices, conv kernels flattened), AdamW for the others"""
    def __init__(self, groups, weight_decay=0.0, momentum=0.95, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(groups, dict(weight_decay=weight_decay, momentum=momentum, betas=betas, eps=eps, muon=False))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for q in g["params"]:
                if q.grad is None:
                    continue
                st = self.state[q]
                q.mul_(1 - g["lr"] * g["weight_decay"])
                if g["muon"]:
                    buf = st.setdefault("buf", torch.zeros_like(q))
                    buf.lerp_(q.grad, 1 - g["momentum"])
                    u = q.grad.lerp(buf, g["momentum"]).reshape(len(q), -1)
                    u = newton_schulz(u) * 0.2 * max(u.shape) ** 0.5     # update RMS matched to AdamW (Liu et al. 2025), so the AdamW lr applies
                    q.add_(u.view_as(q).to(q.dtype), alpha=-g["lr"])
                else:
                    st["t"] = st.get("t", 0) + 1
                    m = st.setdefault("m", torch.zeros_like(q)); v = st.setdefault("v", torch.zeros_like(q))
                    b1, b2 = g["betas"]
                    m.lerp_(q.grad, 1 - b1); v.mul_(b2).addcmul_(q.grad, q.grad, value=1 - b2)
                    den = (v / (1 - b2 ** st["t"])).sqrt_().add_(g["eps"])
                    q.addcdiv_(m, den, value=-g["lr"] / (1 - b1 ** st["t"]))


def train_model(train_names, seed, ckpt_path, fixed=0):
    fixed = fixed or args.fixed_epochs
    seed_all(seed)
    T = build_train(train_names)
    model = build_model().to(DEVICE)
    if hasattr(model, "set_pair_counts"):
        counts = np.zeros(len(DATASETS_ALL), dtype=np.float32)
        for d, (a_, b_) in T["ranges"].items():
            counts[DS_INDEX[d]] = b_ - a_
        model.set_pair_counts(counts)
    if args.init_encoder:                     # E13: reuse E1's encoder so only the head (and conditioning) differs
        src = torch.load(args.init_encoder, map_location=DEVICE, weights_only=False)["state_dict"]
        enc = {k: v for k, v in src.items() if k.split(".")[0] in ENCODER_PARTS}
        model.load_state_dict(enc, strict=False)
        log(f"encoder copied from {args.init_encoder} ({len(enc)} tensors)")
        if args.freeze_encoder:
            for k, q in model.named_parameters():
                if k.split(".")[0] in ENCODER_PARTS:
                    q.requires_grad_(False)
    if args.encoder in ("rnafm_ft", "splicebert_ft", "hyenadna_ft"):    # pretrained layers move slowly, the new readout at the usual rate
        groups = [dict(params=model.fm.parameters(), lr=args.encoder_lr), dict(params=model.head.parameters(), lr=args.lr)]
        opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    elif args.encoder == "evormd":            # the paper: Adam, one learning rate for RNA-FM and the readout (1e-3)
        rest = [q for k, q in model.named_parameters() if not k.startswith("fm.")]
        opt = torch.optim.AdamW([dict(params=model.fm.parameters(), lr=args.encoder_lr), dict(params=rest, lr=args.lr)],
                                weight_decay=args.weight_decay)
    elif args.optimizer == "sfadamw":
        import schedulefree
        opt = schedulefree.AdamWScheduleFree([q for q in model.parameters() if q.requires_grad], lr=args.lr,
                                             weight_decay=args.weight_decay, warmup_steps=args.warmup_steps)
    elif args.optimizer == "muon":            # hidden matrices: conv kernels, BiLSTM, linear layers; embeddings / biases / norms / head: AdamW
        mat = [q for k, q in model.named_parameters() if q.requires_grad and q.ndim >= 2 and min(len(q), q[0].numel()) > 1
               and not isinstance(dict(model.named_modules()).get(k.rsplit(".", 1)[0]), nn.Embedding)]
        ids = {id(q) for q in mat}
        rest = [q for q in model.parameters() if q.requires_grad and id(q) not in ids]
        opt = Muon([dict(params=mat, lr=args.muon_lr or args.lr, muon=True), dict(params=rest, lr=args.lr, muon=False)],
                   weight_decay=args.weight_decay)
        log(f"muon on {sum(q.numel() for q in mat):,} params, AdamW on {sum(q.numel() for q in rest):,}")
    elif args.head_wd_mod is not None or args.head_wd_ds is not None or args.head_wd_sp is not None:
        # hierarchical shrinkage: each level of the head gets its own weight decay, so a dataset with few pairs is
        # pulled back towards its modification's head (large --head_wd_ds) while the modification level stays free
        level = {"mod_w": args.head_wd_mod, "mod_b": args.head_wd_mod, "head_w": args.head_wd_ds, "head_b": args.head_wd_ds,
                 "sp_w": args.head_wd_sp, "sp_b": args.head_wd_sp,
                 # the gate's levels shrink like the head's: towards 0, which is "this level says nothing" and
                 # leaves the gate at its global value
                 "g_mod": args.head_wd_mod, "g_sp": args.head_wd_sp, "g_ds": args.head_wd_ds}
        groups, rest = [], []
        for k, q in model.named_parameters():
            if not q.requires_grad:
                continue
            wd = level.get(k.split(".")[0])
            if wd is None:
                rest.append(q)
            else:
                groups.append(dict(params=[q], lr=args.lr, weight_decay=wd))
        opt = torch.optim.AdamW([dict(params=rest, lr=args.lr, weight_decay=args.weight_decay)] + groups)
        log(f"head weight decay: mod {args.head_wd_mod}, species {args.head_wd_sp}, dataset {args.head_wd_ds}, "
            f"rest {args.weight_decay}")
    else:
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    ema = copy.deepcopy(model) if args.ema else None
    ema_steps = 0
    snaps, avgm = [], copy.deepcopy(model) if args.avg_last else None
    rng = np.random.default_rng(seed)
    warm = min(args.warmup_steps, max(1, math.ceil(len(epoch_index(T, np.random.default_rng(seed))) / args.batch_pairs)))
    if args.optimizer == "sfadamw":         # schedule-free: its own warmup, no schedule
        lr_at = lambda s: 1.0
    elif args.wsd:
        tot = args.epochs * max(1, math.ceil(len(epoch_index(T, np.random.default_rng(seed))) / args.batch_pairs))
        lr_at = lambda s: min(1.0, (s + 1) / warm, max(0.0, (tot - s) / (args.wsd * tot)))
    elif args.cosine:
        cos_steps = args.epochs * max(1, math.ceil(len(epoch_index(T, np.random.default_rng(seed))) / args.batch_pairs))
        lr_at = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cos_steps)))
    else:
        lr_at = lambda s: min(1.0, (s + 1) / warm)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = CFG["amp"] and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and AMP_DTYPE == torch.float16)
    B = args.batch_pairs
    hist, best, bad, start = [], dict(score=-1.0, state=None, epoch=0), 0, 1
    ck = None
    if ckpt_path.exists():
        try:
            ck = torch.load(ckpt_path, weights_only=False)
        except Exception as e:
            # A job killed mid-save (an OOM kill, a time limit) used to leave a truncated zip here, and the run
            # then died on every retry instead of redoing one dataset. `snaps`, `ema_steps` and the fresh
            # `hist/best/bad/start` are already set above, so dropping the file is a clean restart of this dataset.
            log(f"checkpoint {ckpt_path.name} unreadable ({type(e).__name__}), training this dataset from scratch")
            ckpt_path.unlink()
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); rng.bit_generator.state = ck["rng"]
        hist, best, bad, start = ck["hist"], ck["best"], ck["bad"], ck["epoch"] + 1
        if ema is not None:
            ema.load_state_dict(ck["ema"]); ema_steps = ck["ema_steps"]
        snaps = ck.get("snaps", [])
        log(f"resumed from epoch {ck['epoch']}")
    log(f"=== {len(train_names)} dataset(s)  pairs={len(T['pos']):,}  warmup={warm}  params={sum(q.numel() for q in model.parameters()):,}")
    if DEVICE.type == "cuda":                 # the dedup pass peaks much higher than training: report the training peak
        torch.cuda.reset_peak_memory_stats()
    for ep in range(start, (fixed or args.epochs) + 1):
        if bad >= args.patience and not fixed:
            break
        model.train()
        if args.optimizer == "sfadamw":
            opt.train()
        sel = torch.from_numpy(epoch_index(T, rng, ep)).to(DEVICE)
        total, t0 = 0.0, time.time()
        for i in range(0, len(sel), B):
            idx = sel[i:i + B]
            n = len(idx)
            x = as_input(torch.cat([T["pos"][idx], T["neg"][idx]]))
            a = torch.cat([T["apos"][idx], T["aneg"][idx]]) if "apos" in T else None
            ds = T["dsid"][idx]
            ds = torch.cat([ds, ds])
            y = torch.cat([torch.ones(n, device=DEVICE), torch.zeros(n, device=DEVICE)])
            with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=use_amp):
                logit = run(model, x, ds, a, y)
                loss = F.binary_cross_entropy_with_logits(logit.float(), y)
                if args.loss == "pair":
                    loss = loss + CFG["pair_weight"] * F.softplus(logit[n:] - logit[:n]).float().mean()
                if args.ann_gate_l1:
                    pen = model.gate_l1() if hasattr(model, "gate_l1") else None
                    if pen is not None:
                        loss = loss + args.ann_gate_l1 * pen.float()
                if "teacher" in T:                    # distil the chosen teacher where it has a logit (soft BCE, temperature T)
                    t = torch.cat([T["teacher"][idx], T["teacher"][T["n"] + idx]])
                    m = ~torch.isnan(t)
                    if m.any():
                        tau = args.distill_T
                        kd = F.binary_cross_entropy_with_logits(logit.float()[m] / tau, torch.sigmoid(t[m] / tau)) * tau ** 2
                        loss = loss + args.distill_weight * kd * m.float().mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:                   # decay ramps up so the early average is not dominated by the random init
                ema_steps += 1
                dk = min(args.ema, (1 + ema_steps) / (10 + ema_steps))
                with torch.no_grad():
                    pe = [q for q in ema.parameters() if q.dtype.is_floating_point]
                    torch._foreach_lerp_(pe, [q for q in model.parameters() if q.dtype.is_floating_point], 1 - dk)
            total += loss.item() * n
        train_sec = time.time() - t0
        if args.optimizer == "sfadamw":         # evaluate at the averaged point
            opt.eval()
        scores, em = {}, ema if ema is not None else model
        if args.avg_last:                       # uniform average of the last avg_last epoch-end weights
            snaps = (snaps + [{k: v.detach().cpu().clone() for k, v in model.state_dict().items()}])[-args.avg_last:]
            avgm.load_state_dict({k: (sum(sn[k].float() for sn in snaps) / len(snaps)).to(v.dtype) if v.is_floating_point() else v
                                  for k, v in snaps[-1].items()})
            em = avgm
        for d in train_names:
            if len(D[d]["yval"]) and 0 < D[d]["yval"].sum() < len(D[d]["yval"]):
                scores[d] = average_precision_score(D[d]["yval"], predict(em, D[d]["Xval"], DS_INDEX[d],
                                                                           args.predict_batch, D[d].get("Aval")))
        macro = float(np.mean(list(scores.values()))) if scores else 0.0
        gpu_gb = torch.cuda.max_memory_reserved() / 2 ** 30 if DEVICE.type == "cuda" else 0.0
        gpu_alloc = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE.type == "cuda" else 0.0
        hist.append(dict(epoch=ep, train_loss=total / max(len(sel), 1), val_macro_auprc=macro, train_sec=train_sec,
                         sec=time.time() - t0, gpu_gb=round(gpu_gb, 2), gpu_alloc_gb=round(gpu_alloc, 2)))
        log(f"epoch {ep:3d}  loss {hist[-1]['train_loss']:.4f}  val macro AUPRC {macro:.4f}  train {train_sec:.0f}s  "
            f"total {hist[-1]['sec']:.0f}s  peak GPU {gpu_alloc:.1f} GB used / {gpu_gb:.1f} GB reserved")
        if fixed:                                 # no validation: keep the last epoch
            best, bad = dict(score=macro, state={k: v.detach().cpu().clone() for k, v in em.state_dict().items()}, epoch=ep), 0
        elif ep <= args.stage1_epochs:            # stage 1 (large datasets only): no selection, no patience
            pass
        elif macro > best["score"]:
            best, bad = dict(score=macro, state={k: v.detach().cpu().clone() for k, v in em.state_dict().items()}, epoch=ep), 0
        else:
            bad += 1
        tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")   # write then rename: a kill leaves a stray .tmp, never a torn .pt
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        rng=rng.bit_generator.state, hist=hist, best=best, bad=bad, epoch=ep,
                        ema=ema.state_dict() if ema is not None else None, ema_steps=ema_steps, snaps=snaps), tmp)
        tmp.replace(ckpt_path)
    model.load_state_dict(best["state"])
    return model, best["epoch"], pd.DataFrame(hist)


EPOCHS = {d: max(1, int(e)) for d, e in pd.read_csv(args.fixed_epochs_csv).set_index("dataset").best_epoch.dropna().items()} if args.fixed_epochs_csv else {}
THRESH = pd.read_csv(args.thresholds).set_index("dataset").threshold.dropna().to_dict() if args.thresholds else {}


def context_subset(te, prob):
    pos, neg = balance_1to1(te.assign(prob=prob), True)
    sub = pd.concat([pos, neg])
    return sub.label.values.astype(int), te.assign(prob=prob).set_index("row").loc[sub.row.values, "prob"].values


def evaluate(model, d, head_d, name, best_epoch):
    j = DS_INDEX[head_d]
    pva = predict(model, D[d]["Xval"], j, args.predict_batch, D[d].get("Aval"))
    if len(pva) and head_d == d:          # out-of-fold predictions of this fold: cv.py pools them over folds and seeds
        pd.DataFrame(dict(row=D[d]["val"].row.values, label=D[d]["yval"].astype(np.int8),
                          prob=pva.astype(np.float32))).to_parquet(OUT / f"valpred_{d}.parquet", index=False)
    thr = THRESH.get(d, best_threshold(D[d]["yval"], pva))
    te = D[d]["test"]
    pte = predict(model, fetch(te.row.values), j, args.predict_batch, fetch_a(te.row.values))
    yte = te.label.values.astype(int)
    if HAS_CONSERVED:            # homology split: conserved = the site's homology group spans 2+ species
        hom = te.conserved.values.astype(bool)
    else:
        hom = te.row.map(HOMOLOG[d].set_index("row").homolog_other).fillna(False).astype(bool).values if d in HOMOLOG else np.zeros(len(te), bool)
    pd.DataFrame(dict(row=te.row.values, label=yte, prob=pte.astype(np.float32), homolog_other=hom)).to_parquet(OUT / f"pred_{d}{'_x' + head_d if head_d != d else ''}.parquet", index=False)
    r = dict(dataset=d, assembly=ASSEMBLY[d], modification=MOD[d], length=L, model=name, base=BASE + ("_xspecies" if head_d != d else ""),
             fold=args.fold, seed=args.seed, head_from=head_d, train_pairs=len(D[d]["pos_rows"]), train_pairs_dropped=DROPPED.get(d, 0),
             train_pairs_dropped_self=SELF_DROPPED.get(d, 0), test_leak_pct=LEAK.get(d, np.nan), test_leak_neg_pct=LEAK_NEG.get(d, np.nan),
             best_epoch=best_epoch, threshold=round(thr, 3), share=args.share, loss=args.loss, context_match=not args.no_context_match)
    yc, pc = context_subset(te, pte)
    parts = ([("val", metrics(D[d]["yval"].astype(int), pva, thr))] if len(pva) else []) + [("test", metrics(yte, pte, thr)), ("testctx", metrics(yc, pc, thr))]
    for prefix, m in parts:
        r.update({f"{prefix}_{k}": (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()})
    log(f"{d:28s} head={head_d:28s} test AUROC {r['test_auroc']:.4f}  AUPRC {r['test_auprc']:.4f}  MCC {r['test_mcc']:.4f}  ctx AUROC {r['testctx_auroc']:.4f}")
    return r


def source_head(d):
    same = [t for t in names if MOD[t] == MOD[d]]
    if not same:
        return None
    return next((t for t in same if ASSEMBLY[t] == "hg38"), max(same, key=lambda t: len(D[t]["pos_rows"])))


# not in a read-only mode: --score_heads, --ism and --bench_speed act on a finished run, and rewriting its
# config.json makes the record of how it was trained depend on what was done to it afterwards. One of them
# added a `bench_speed` key to the final model's config on 2026-11-06.
if not (args.score_heads or args.ism or args.score_seqs or args.bench_speed or args.dump_embed or args.annot_perm
        or args.score_cross or args.knockout or args.cross_mod_overlap or args.dump_train_pairs):
    json.dump(CFG | dict(name=NAME, base=BASE, datasets=DATASETS_ALL, holdout=holdout), open(OUT / "config.json", "w"), indent=1, default=str)
if args.dump_embed:
    # The encoder embedding of a sample of test sites, for the UMAP panel. Read-only, like --ism: it loads
    # the run's own model.pt through build_model() and writes a parquet, and touches nothing in OUT.
    #
    # The embedding is what the head sees -- `HiRM2.embed(x)`, the 256-d vector the four head levels each
    # project onto -- NOT the logit. A UMAP of logits would be a UMAP of the answer.
    if not (OUT / "model.pt").exists():
        raise SystemExit(f"--dump_embed: {OUT} has no model.pt")
    blob = torch.load(OUT / "model.pt", map_location=DEVICE, weights_only=False)
    model = build_model().to(DEVICE)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    if not hasattr(model, "embed"):
        raise SystemExit(f"--dump_embed: {args.encoder} has no .embed(); only HiRM2 exposes one")
    rng = np.random.default_rng(args.seed)
    rows, zs = [], []
    for d in DATASETS_ALL:
        te = D[d]["test"]
        for lab in (1, 0):
            sub = te[te.label == lab]
            if not len(sub):
                continue
            take = sub if len(sub) <= args.embed_n else sub.iloc[
                rng.choice(len(sub), args.embed_n, replace=False)]
            X_ = fetch(take.row.values)
            A_ = fetch_a(take.row.values)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=AMP_DTYPE,
                                                 enabled=DEVICE.type == "cuda"):
                for i in range(0, len(X_), args.predict_batch):
                    xb = as_input(X_[i:i + args.predict_batch].to(DEVICE, non_blocking=True))
                    ab = None if A_ is None else A_[i:i + args.predict_batch].to(DEVICE, non_blocking=True)
                    dsb = torch.full((len(xb),), DS_INDEX[d], device=DEVICE, dtype=torch.long)
                    zs.append(model.represent(xb, ab, dsb).float().cpu().numpy())
            rows.append(take.assign(ds=d))
        log(f"embed {d}")
    meta_out = pd.concat(rows, ignore_index=True)[["row", "ds", "label"]]
    Z = np.concatenate(zs)
    assert len(Z) == len(meta_out), f"{len(Z)} embeddings for {len(meta_out)} rows"
    dest = Path(args.dump_embed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.concat([meta_out.reset_index(drop=True),
                        pd.DataFrame(Z.astype(np.float32),
                                     columns=[f"z{i}" for i in range(Z.shape[1])])], axis=1)
    out_df.to_parquet(dest, index=False)
    log(f"wrote {dest}  {out_df.shape}")
    raise SystemExit(0)

if args.score_seqs:
    # Score sequences that are not rows of the store -- the two alleles of a variant, a designed reporter. It goes
    # through build_model() and the run's own model.pt for the same reason --ism does: a hand-written copy of the
    # architecture would score a model the paper does not contain. The head is chosen by `dataset`, so a
    # sequence is scored exactly as a test row of that species-modification pair would be.
    #
    # A sequence shorter than the stored 1001 nt is padded with N (token 4, the embedding's padding index) on
    # both sides; the model crops its own window around the centre, so only the central --window nt matter.
    if not (OUT / "model.pt").exists():
        raise SystemExit(f"--score_seqs: {OUT} has no model.pt")
    blob = torch.load(OUT / "model.pt", map_location=DEVICE, weights_only=False)
    model = build_model().to(DEVICE)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    lev = set(args.score_levels.split(","))
    if not lev <= {"glob", "mod", "sp", "ds"}:
        raise SystemExit(f"--score_levels: unknown level in {args.score_levels}")
    # Only HiRM2 has the four-level head. A comparison method scored through --score_seqs (the Q14 specialist is
    # YModPred) has no such attributes, so restricting levels is meaningless there and asking for it is an error
    # rather than something to apply silently.
    LEVELS = {"glob": "use_glob", "mod": "use_mod", "sp": "use_sp", "ds": "use_ds_head"}
    if any(hasattr(model, a) for a in LEVELS.values()):
        for name, attr in LEVELS.items():
            setattr(model, attr, getattr(model, attr) and name in lev)
    elif lev != {"glob", "mod", "sp", "ds"}:
        raise SystemExit(f"--score_levels {args.score_levels}: {type(model).__name__} has no four-level head")
    src = Path(args.score_seqs)
    q = pd.read_parquet(src)
    bad = sorted(set(q.dataset) - set(DS_INDEX))
    if bad:
        raise SystemExit(f"--score_seqs: unknown pairs {bad[:5]}")
    code = np.full(256, 4, np.int8)
    for i_, ch in enumerate("ACGU"):
        code[ord(ch)] = i_
        code[ord(ch.lower())] = i_
    code[ord("T")] = code[ord("t")] = 3
    L_ = 1001
    toks = np.full((len(q), L_), 4, np.int8)
    for i_, sq in enumerate(q.seq.astype(str)):
        if len(sq) % 2 == 0 or len(sq) > L_:
            raise SystemExit(f"--score_seqs: row {i_} has length {len(sq)}; need odd and <= {L_}")
        o = (L_ - len(sq)) // 2
        toks[i_, o:o + len(sq)] = code[np.frombuffer(sq.encode(), np.uint8)]
    Xq = torch.from_numpy(toks)
    Aq = fetch_a(q.row.values) if ("row" in q.columns and ANN is not None) else None
    if args.score_feats:
        if ANN is None:
            raise SystemExit("--score_feats needs --annot (the run's own feature store, for its columns)")
        _f = np.load(args.score_feats).astype(np.float32)
        if _f.shape != (len(q), ANN.shape[1]) or not np.isfinite(_f).all():
            raise SystemExit(f"--score_feats: shape {_f.shape}, need ({len(q)}, {ANN.shape[1]}) and finite")
        Aq = torch.from_numpy(_f)
    if ANN is not None and Aq is None:
        raise SystemExit("--score_seqs: this run uses --annot; give a row column or --score_feats")
    logit = np.zeros(len(q), np.float32)
    for d_, idx in q.groupby("dataset").indices.items():
        j = DS_INDEX[d_]
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
            for i_ in range(0, len(idx), args.predict_batch):
                ii = idx[i_:i_ + args.predict_batch]
                xb = as_input(Xq[ii].to(DEVICE))
                ab = None if Aq is None else Aq[ii].to(DEVICE)
                dsb = torch.full((len(ii),), j, device=DEVICE, dtype=torch.long)
                logit[ii] = run(model, xb, dsb, ab).float().cpu().numpy()
    q["logit"] = logit
    tag = "" if lev == {"glob", "mod", "sp", "ds"} else "_" + "".join(sorted(lev))
    if args.score_feats:
        tag += "_annot"
    dest = src.with_name(src.stem + f"_scored{tag}.parquet")
    q.to_parquet(dest, index=False)
    log(f"score_seqs: {len(q):,} sequences over {q.dataset.nunique()} pairs, head levels "
        f"{','.join(sorted(lev))} -> {dest}")
    raise SystemExit(0)

if args.score_cross:
    # Every sampled test positive of pair d is scored through its own head and through the head of every pair
    # whose modification differs from d's. A score over that pair's OOF threshold is a call of the wrong
    # modification. The sample is fixed by seed 0 and identical for every model, so the methods see the same sites.
    if not (OUT / "model.pt").exists():
        raise SystemExit(f"--score_cross: {OUT} has no model.pt")
    blob = torch.load(OUT / "model.pt", map_location=DEVICE, weights_only=False)
    model = build_model().to(DEVICE)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    rng_ = np.random.default_rng(0)
    parts = []
    for d in DATASETS_ALL:
        te = D[d]["test"]
        r_ = np.sort(te.row.values[te.label.values == 1])
        if len(r_) > args.score_cross:
            r_ = np.sort(rng_.choice(r_, args.score_cross, replace=False))
        if not len(r_):
            continue
        Xp = fetch(r_)
        Ap = fetch_a(r_) if ANN is not None else None
        heads = [h for h in DATASETS_ALL if MOD[h] != MOD[d]] + [d]
        for h in heads:
            j = DS_INDEX[h]
            lg = np.zeros(len(r_), np.float32)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
                for i_ in range(0, len(r_), args.predict_batch):
                    xb = as_input(Xp[i_:i_ + args.predict_batch].to(DEVICE))
                    ab = None if Ap is None else Ap[i_:i_ + args.predict_batch].to(DEVICE)
                    dsb = torch.full((len(xb),), j, device=DEVICE, dtype=torch.long)
                    lg[i_:i_ + len(xb)] = run(model, xb, dsb, ab).float().cpu().numpy()
            parts.append(pd.DataFrame(dict(true_ds=d, row=r_, head_ds=h, logit=lg)))
        log(f"score_cross: {d} {len(r_)} positives x {len(heads)} heads")
    dest = OUT / "cross_mod_scores.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(dest, index=False)
    log(f"score_cross -> {dest}")
    raise SystemExit(0)

if args.ism:
    # In-silico mutagenesis, for figure 4. Like --score_heads and --bench_speed it goes through build_model()
    # and the run's own model.pt: scripts/ism.py carries a THIRD hand-written copy of the architecture (the
    # retired CNN-BiLSTM, conditioning embeddings and all), and mutating a model the paper does not contain
    # would produce a motif figure about nothing.
    #
    # One dataset per modification -- human where it exists, else the one with the most test positives -- and
    # the positives the model already calls, since asking which bases support a call the model does not make
    # has no answer. Effect of a position = logit(original) - mean logit(its three single-base mutants), so
    # positive means the original base supports the call.
    if not (OUT / "model.pt").exists():
        raise SystemExit(f"--ism: {OUT} has no model.pt")
    blob = torch.load(OUT / "model.pt", map_location=DEVICE, weights_only=False)
    model = build_model().to(DEVICE)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    dest = Path(args.ism)
    dest.mkdir(parents=True, exist_ok=True)
    # The centre is the centre of the STORED window (1001 nt), not of --window: HiRM2.embed crops the input
    # itself, around (x.shape[1] - 1) // 2. Taking it from --window put the sweep at position 100 of a 1001-nt
    # row -- 400 nt from the modified base and outside the model's field of view entirely, which is why the
    # first run returned effects of 2e-4, pure float noise. That it returned noise rather than nothing is a
    # useful check in itself: the crop does what it says.
    seen = args.window or 1001                       # how much of the row the model actually looks at
    wide = min(args.ism_wide, (seen - 1) // 2)       # beyond this the effect is zero by construction

    def logits(X_, j, A_=None):
        """A_ is the annotation of each row of X_; a mutated copy of a site keeps the site's own annotation,
        so what the sweep measures stays the effect of the base and not of a feature that moved with it."""
        out = []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
            for i in range(0, len(X_), args.predict_batch):
                xb = as_input(X_[i:i + args.predict_batch].to(DEVICE, non_blocking=True))
                ab = None if A_ is None else A_[i:i + args.predict_batch].to(DEVICE, non_blocking=True)
                dsb = torch.full((len(xb),), j, device=DEVICE, dtype=torch.long)
                out.append(run(model, xb, dsb, ab).float().cpu())
        return torch.cat(out) if out else torch.zeros(0)

    if args.ism_datasets:
        chosen = [(MOD[d], d) for d in args.ism_datasets.split(",")]
        unknown = [d for _, d in chosen if d not in DATASETS_ALL]
        if unknown:
            raise SystemExit(f"--ism_datasets names pairs that do not exist: {unknown}")
    else:
        by_mod = {}
        for d in DATASETS_ALL:
            by_mod.setdefault(MOD[d], []).append(d)
        chosen = [(mod, next((c for c in cand if ASSEMBLY[c] == "hg38"), None)
                   or max(cand, key=lambda c: int((D[c]["test"].label == 1).sum())))
                  for mod, cand in sorted(by_mod.items())]
    jobs = [(mod, pick, "", None) for mod, pick in chosen]
    if args.ism_groups:
        G = pd.read_parquet(args.ism_groups)
        unknown = sorted(set(G.dataset) - set(DATASETS_ALL))
        if unknown:
            raise SystemExit(f"--ism_groups names pairs that do not exist: {unknown}")
        jobs = [(MOD[d], d, f"__{g}", set(gg.row.astype(np.int64)))
                for (d, g), gg in G.groupby(["dataset", "group"], sort=True)]
    for mod, pick, suffix, only_rows in jobs:
        te = D[pick]["test"]
        rows_pos = te[te.label == 1]
        if only_rows is not None:
            if (dest / f"ism_fine_{pick}{suffix}.npz").exists():
                log(f"ism {pick}{suffix}: already written, skipped")      # so a killed group run can resume
                continue
            rows_pos = rows_pos[rows_pos.row.isin(only_rows)]
            if args.ism_shuffle_seed >= 0:
                rows_pos = rows_pos.sample(frac=1.0, random_state=args.ism_shuffle_seed)
            # The selection below is "the first --ism_n called positives in test order", so only the prefix of
            # rows_pos up to the --ism_n-th called one matters. Find that prefix in chunks instead of scoring the
            # whole group (209,510 human positives): the selected sites are identical, the cost is not.
            jj, thr_, found, L = DS_INDEX[pick], THRESH.get(pick, 0.5), 0, 0
            while L < len(rows_pos) and found < args.ism_n:
                ch = rows_pos.row.values[L:L + 2048]
                lg_ = logits(fetch(ch), jj, fetch_a(ch))
                hit = (torch.sigmoid(lg_) >= thr_).numpy()
                need = args.ism_n - found
                if hit.sum() >= need:
                    L += int(np.flatnonzero(hit)[need - 1]) + 1
                    found = args.ism_n
                else:
                    L += len(ch)
                    found += int(hit.sum())
            log(f"ism {pick}{suffix}: {len(rows_pos):,} positives in the group, first {args.ism_n} called within "
                f"the first {L:,}")
            rows_pos = rows_pos.iloc[:L]
        if not len(rows_pos):
            log(f"ism {mod}: {pick} has no test positive, skipped")
            continue
        Xp = fetch(rows_pos.row.values)   # not `X`: that name is the global sequence store fetch() reads
        Ap = fetch_a(rows_pos.row.values)
        centre = (Xp.shape[1] - 1) // 2
        j = DS_INDEX[pick]
        base = logits(Xp, j, Ap)
        thr = THRESH.get(pick, 0.5)
        keep = (torch.sigmoid(base) >= thr).nonzero().flatten()[: args.ism_n]
        if len(keep) < 5:
            log(f"ism {mod}: {pick} has {len(keep)} called positives, skipped")
            continue
        Xk, bk = Xp[keep], base[keep]
        Ak = None if Ap is None else Ap[keep]
        for tag, flank, nmax in (("fine", args.ism_flank, args.ism_n), ("wide", wide, args.ism_wide_n)):
            Xs, bs_ = Xk[:nmax], bk[:nmax]
            As = None if Ak is None else Ak[:nmax]
            pos = list(range(centre - flank, centre + flank + 1))
            eff = np.zeros((len(Xs), len(pos)), np.float32)
            for pi, q in enumerate(pos):
                if q == centre:
                    continue                                  # the modified base itself is never mutated
                acc = torch.zeros(len(Xs))
                for b in range(4):
                    m = Xs.clone()
                    same = m[:, q] == b
                    m[:, q] = b
                    lg = logits(m, j, As)
                    acc += torch.where(same, bs_, lg)          # a "mutant" equal to the original contributes it
                eff[:, pi] = (bs_ - (acc - bs_) / 3).numpy()
            # `rows` is the meta.parquet row id of each scored site, in the order the arrays are in.
            # Without it an npz cannot be joined to anything else -- figure 6f needs the site's sequence to
            # fold its mutants, and reconstructing the selection from the thresholds is guesswork.
            np.savez_compressed(dest / f"ism_{tag}_{pick}{suffix}.npz", effect=eff,
                                onehot=np.eye(4, dtype=np.int8)[np.clip(Xs[:, pos].numpy(), 0, 3)],
                                rows=rows_pos.row.values[keep.numpy()][:nmax].astype(np.int64),
                                centre=flank, dataset=pick, modification=mod, n=len(Xs))
            log(f"ism {mod:<6} {pick + suffix:<18} {tag:<4} {len(Xs)} positives x {len(pos)} positions")
    raise SystemExit(0)

if args.annot_perm:
    # Which annotation feature does each modification actually use? Permutation importance on the test part:
    # shuffle one column among the rows of one pair, keeping its marginal distribution, and measure what the
    # pair's AUPRC loses. Done per pair and then averaged per modification, it is the "16 modifications x N
    # features" attribution matrix the design spec asks for (C.7), for annotation instead of for enzymes.
    #
    # A feature that costs nothing here is not necessarily useless -- it may be redundant with another column
    # that stayed in place -- so read a zero as "not relied upon on its own", not as "drop it".
    if ANN is None:
        raise SystemExit("--annot_perm needs --annot")
    if not (OUT / "model.pt").exists():
        raise SystemExit(f"--annot_perm: {OUT} has no model.pt")
    dest = Path(args.annot_perm)
    dest.mkdir(parents=True, exist_ok=True)
    blob = torch.load(OUT / "model.pt", map_location=DEVICE, weights_only=False)
    model = build_model().to(DEVICE)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    names = json.load(open(Path(args.annot) / "cols.json"))["names"]
    rng = np.random.default_rng(args.seed)
    rows_out = []
    for d in DATASETS_ALL:
        te = D[d]["test"]
        if te.label.nunique() < 2:
            continue
        if len(te) > args.perm_cap:
            keep = rng.choice(len(te), args.perm_cap, replace=False)
            keep.sort()
            te = te.iloc[keep]
        y = te.label.values.astype(int)
        X_ = fetch(te.row.values)
        A_ = fetch_a(te.row.values)
        j = DS_INDEX[d]
        dsb_all = torch.full((len(te),), j, device=DEVICE, dtype=torch.long)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=AMP_DTYPE,
                                             enabled=DEVICE.type == "cuda"):
            zs = []
            for i in range(0, len(X_), args.predict_batch):
                xb = as_input(X_[i:i + args.predict_batch].to(DEVICE, non_blocking=True))
                zs.append(model.embed(xb).float())
            zseq = torch.cat(zs)                      # the sequence half, computed once
            Ad = A_.to(DEVICE)

            def auprc_of(a_mat):
                out = []
                for i in range(0, len(zseq), 8192):
                    v = torch.cat([zseq[i:i + 8192],
                                   model.annot(a_mat[i:i + 8192], dsb_all[i:i + 8192]).float()], dim=-1)
                    out.append(model.score(v, dsb_all[i:i + 8192]).float().cpu())
                return float(average_precision_score(y, torch.cat(out).numpy()))

            base = auprc_of(Ad)
            for c, name in enumerate(names):
                perm = torch.from_numpy(rng.permutation(len(te))).to(DEVICE)
                a2 = Ad.clone()
                a2[:, c] = Ad[perm, c]
                shuffled = auprc_of(a2)        # once, not twice: the call is the expensive part
                rows_out.append(dict(ds=d, modification=MOD[d], assembly=ASSEMBLY[d], feature=name,
                                     n=len(te), pos=int(y.sum()), auprc=base,
                                     auprc_perm=shuffled, drop=base - shuffled))
        log(f"annot_perm {d}: base AUPRC {base:.4f}")
    df = pd.DataFrame(rows_out)
    df.to_csv(dest / "annot_perm.csv", index=False)
    mat = df.pivot_table(index="modification", columns="feature", values="drop", aggfunc="mean")
    mat.to_csv(dest / "annot_perm_by_mod.csv")
    log(f"wrote {dest}/annot_perm.csv ({len(df)} rows) and annot_perm_by_mod.csv")
    raise SystemExit(0)

if args.bench_speed:
    # Inference throughput for the speed-vs-accuracy panel. It lives here rather than in scripts/bench_speed.py
    # because that file builds its own copy of the model from scripts/hirm_model.py -- the RETIRED CNN-BiLSTM --
    # and a benchmark of a model the paper does not contain is worse than no benchmark. Going through
    # build_model() means the thing being timed is, by construction, the thing that would be trained.
    #
    # Untrained weights: throughput does not depend on their values, only on the shapes.
    import time as _time
    # A FEATURE_ENCODERS run normally reads precomputed features, so `build_model()` alone is a head and
    # timing it would report a tenth of a percent of the real cost. Here the pretrained encoder is built and
    # timed WITH the head, from the same uint8 window every other method gets -- which is what puts all
    # twelve methods of figure 3f on one footing. The adapters are the ones rnafm_extract.py used to write
    # the stores, so the features being timed are the features the head was trained on.
    fm_feat = None
    if BENCH_FM:
        # no sys.path juggling: python already puts this script's own directory first, which is where
        # rnafm.py and fm_models.py live. (`sys` is not imported in this module at all.)
        if args.encoder == "rnafm":
            import rnafm as _rnafm
            _enc = _rnafm.load(DEVICE).half()
            _c = (1001 - 1) // 2

            def fm_feat(xb):
                h = _enc(_rnafm.tokenize(xb))[:, 1:-1]
                return torch.cat([h[:, _c], h.mean(1)], 1).float()
        else:
            import fm_models as _fm
            _ad = _fm.get(args.encoder)
            fm_feat = lambda xb: _ad.features(xb).float()          # noqa: E731
        with torch.no_grad():
            probe = fm_feat(torch.zeros(2, 1001, dtype=torch.uint8, device=DEVICE))
        CFG["feat_dim"] = int(probe.shape[1])
        log(f"bench: {args.encoder} encoder built, features {CFG['feat_dim']}-d, timed with the head")

    model = build_model().to(DEVICE).eval()
    # The input is ALWAYS the stored row, 1001 nt, because that is what the pipeline hands every model at
    # training and at prediction: each encoder crops to its own `cfg["window"]` inside its own forward.
    # Until 2026-11-10 the synthetic input was `args.window or 1001`, which fed each model a pre-cropped
    # row -- so multirm was timed on 51 nt of transfer instead of 1001 and came out 10x faster than it is in
    # the pipeline, while the frozen-encoder methods, timed earlier without --window, got the full 1001.
    # The methods were not on the same footing. `--window` still sets the model's own crop, which must match
    # the trained config, and is recorded separately from the input length.
    L_IN = 1001
    w = args.window or 0
    rng_ = np.random.default_rng(0)
    X = torch.from_numpy(rng_.integers(0, 5, size=(8192, L_IN), dtype=np.int8))
    # The annotation branch has to be timed too, or HiRM-ST's number would be HiRM-S's. Random values for the
    # same reason the tokens above are random: throughput depends on the shapes, not on what is in them --
    # standardisation, the gate and the two linear layers are elementwise or dense either way. Without this the
    # bench died on `represent()`, which refuses to run a model trained with --annot and no features.
    A_b = None if ANN is None else torch.from_numpy(
        rng_.standard_normal(size=(len(X), ANN.shape[1])).astype(np.float32))
    best = {}
    for bs in (64, 128, 256, 512, 1024):
        try:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=DEVICE.type == "cuda"):
                step = ((lambda xb, ds_, ab: model(fm_feat(xb), ds_)) if fm_feat
                        else (lambda xb, ds_, ab: run(model, as_input(xb), ds_, ab)))
                slab = (lambda i: (X[i:i + bs].to(DEVICE),
                                   torch.zeros(bs, dtype=torch.long, device=DEVICE),
                                   None if A_b is None else A_b[i:i + bs].to(DEVICE)))
                for i in range(2):                                        # warm-up
                    step(*slab(0))
                torch.cuda.synchronize()
                n, t0 = 0, _time.time()
                while n < args.bench_speed or _time.time() - t0 < 5:
                    step(*slab(n % (len(X) - bs)))
                    n += bs
                torch.cuda.synchronize()
            best[bs] = n / (_time.time() - t0)
        except torch.OutOfMemoryError:
            break
        finally:
            torch.cuda.empty_cache()
    bs = max(best, key=best.get)
    n_par = sum(q.numel() for q in model.parameters())
    if BENCH_FM:
        n_par += sum(q.numel() for q in (_enc if args.encoder == "rnafm" else _ad.m).parameters())
    rec = dict(model=args.tag or args.encoder, params_m=round(n_par / 1e6, 3), end_to_end=True,
               windows_per_s=round(best[bs]), batch=bs, window=w, input_len=L_IN,
               by_batch={k: round(v) for k, v in best.items()}, gpu=torch.cuda.get_device_name())
    out = Path("runs_h/speed/speed.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    raise SystemExit(0)

if args.dump_train_pairs:
    # The training pairs behind `train_pairs` / `train_pairs_dropped` in results.csv, row by row, so the retained
    # set can be inspected without rerunning anything. Read-only. KEEP comes from the run's own dedup cache.
    dp = Path(args.dump_train_pairs)
    dp.mkdir(parents=True, exist_ok=True)
    if args.no_dedup:
        raise SystemExit("--dump_train_pairs needs the deduplication mask: give --dedup_cache_from, not --no_dedup")
    out = []
    for d in names:
        pr, nr = D[d]["pos_rows"], D[d]["neg_rows"]
        k = KEEP.get(d)
        keep = np.ones(len(pr), bool) if k is None else np.asarray(k, bool)
        out.append(pd.DataFrame(dict(pair=d, positive_row=pr, negative_row=nr, retained=keep)))
    t = pd.concat(out, ignore_index=True)
    t.to_parquet(dp / "train_pairs.parquet", index=False)
    g = t.groupby("pair").retained.agg(["size", "sum"]).rename(columns={"size": "before_dedup", "sum": "retained"})
    g["dropped"] = g.before_dedup - g.retained
    g[["before_dedup", "dropped", "retained"]].to_csv(dp / "train_pairs_by_pair.csv")
    n_drop = int((~t.retained).sum())
    log(f"dump_train_pairs: {len(t):,} pairs, {int(t.retained.sum()):,} retained, {n_drop:,} dropped -> {dp}")
    raise SystemExit(0)

if args.cross_mod_overlap:
    # Cross-modification overlap of the test positives, for the professor's round-2 question 7. dedup() loops
    # `for mod in MODS` and so never compared two different modifications; this does exactly that comparison,
    # with the same 41 nt core and the same primitive, and writes a per-row table instead of a mask. Read-only.
    co = Path(args.cross_mod_overlap)
    co.mkdir(parents=True, exist_ok=True)
    mcols = pd.read_parquet(DATA / "meta.parquet", columns=["row", "Assembly", "Chrom", "Pos", "Strand"])
    for _c in ("Assembly", "Chrom", "Strand"):          # 18.8 M Python strings per column otherwise
        mcols[_c] = mcols[_c].astype("category")
    mcols = mcols.set_index("row")

    def coord_keys(rows):
        g = mcols.loc[rows]
        return (g.Assembly.astype(str) + "|" + g.Chrom.astype(str) + ":" + g.Pos.astype(str)
                + ":" + g.Strand.astype(str)).values

    train_rows_by_mod, train_pos_by_mod = {}, {}
    for d in names:
        pr = D[d]["pos_rows"]
        if len(pr):
            train_pos_by_mod.setdefault(MOD[d], []).append(np.unique(pr))
        tr_all = np.unique(np.concatenate([D[d]["pos_rows"], D[d]["neg_rows"]])) if len(pr) else np.zeros(0, np.int64)
        if len(tr_all):
            train_rows_by_mod.setdefault(MOD[d], []).append(tr_all)
    coord_of_mod = {m: set(np.concatenate([coord_keys(r) for r in v])) for m, v in train_rows_by_mod.items()}
    log(f"cross-mod overlap: {len(coord_of_mod)} modifications carry training rows")

    out = []
    for d in DATASETS_ALL:
        te = D[d]["test"]
        rows = te.row.values[te.label.values == 1]
        if not len(rows):
            continue
        Q = fetch(rows)
        others = [m for m in train_pos_by_mod if m != MOD[d]]
        srcs = [fetch(np.concatenate(train_pos_by_mod[m])) for m in others]
        M = min_mismatch_by_source(Q, srcs) if srcs else torch.full((len(Q), 1), 99, dtype=torch.int16)
        mn = M.min(1).values.numpy()
        who = np.array(others)[M.argmin(1).numpy()] if others else np.array([""] * len(Q))
        ck = coord_keys(rows)
        same = np.zeros(len(rows), dtype=bool)
        for m in others:
            same |= np.fromiter((k in coord_of_mod[m] for k in ck), bool, len(ck))
        out.append(pd.DataFrame(dict(ds=d, row=rows, min_mm_other_mod=mn, nearest_other_mod=who,
                                     same_coord_other_mod=same)))
        log(f"cross-mod {d:28s} test positives {len(rows):>7,}  <=8 mm {100*(mn<=args.dedup_max_mismatch).mean():5.1f}%"
            f"  same coordinate {100*same.mean():5.2f}%")
        del Q, srcs
    t = pd.concat(out, ignore_index=True)
    t.to_parquet(co / "cross_mod_overlap.parquet", index=False)
    log(f"wrote {co/'cross_mod_overlap.parquet'}: {len(t):,} test positives")
    raise SystemExit(0)

if args.knockout:
    # Head-component knock-out, at inference: the trained model.pt is loaded once and each configuration switches
    # off one component of w_p = glob + mod[m] + sp[s] + ds[p] (weight AND bias) through the same use_* flags the
    # training ablations use. Thresholds are re-chosen on validation for each configuration, as evaluate() always
    # does. OUT is redirected first, because evaluate() writes pred_/valpred_ files into OUT and the run's own
    # predictions must not be overwritten.
    if not (OUT / "model.pt").exists():
        raise SystemExit(f"--knockout: {OUT} has no model.pt")
    blob = torch.load(OUT / "model.pt", map_location=DEVICE, weights_only=False)
    model = build_model().to(DEVICE)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    OUT = Path(args.knockout)
    OUT.mkdir(parents=True, exist_ok=True)
    full = dict(use_glob=model.use_glob, use_mod=model.use_mod, use_sp=model.use_sp, use_ds_head=model.use_ds_head)
    configs = {"full": {}, "no_glob": {"use_glob": False}, "no_mod": {"use_mod": False}, "no_sp": {"use_sp": False},
               "no_pair": {"use_ds_head": False}, "glob_mod": {"use_sp": False, "use_ds_head": False}}
    want = [c for c in args.knockout_configs.split(",") if c]
    if want:
        _bad = [c for c in want if c not in configs]
        if _bad:
            raise SystemExit(f"--knockout_configs: unknown {_bad}; choose from {sorted(configs)}")
        configs = {c: configs[c] for c in want}
    ko_names = [d for d in args.knockout_datasets.split(",") if d] or names
    _bad = [d for d in ko_names if d not in DS_INDEX]
    if _bad:
        raise SystemExit(f"--knockout_datasets: not pairs of this run: {_bad}")
    rows = []
    for cname, off in configs.items():
        for k, v in full.items():
            setattr(model, k, off.get(k, v))
        for d in ko_names:
            r = evaluate(model, d, d, NAME + "_ko_" + cname, 0)
            r["knockout"] = cname
            rows.append(r)
        pd.DataFrame(rows).to_csv(OUT / "knockout.csv", index=False)
        log(f"knockout {cname}: macro test AUPRC {pd.DataFrame(rows).query('knockout == @cname').test_auprc.mean():.4f}")
    raise SystemExit(0)

if args.score_heads:
    # Cross-head scoring of a run that already exists: every held-out pair scored through every head of its own
    # modification, and through its own head (which for a held-out species is glob + mod, since its species and
    # dataset rows never received a gradient). No training happens here -- the weights come from model.pt -- so
    # the 27-species transfer matrix costs forward passes instead of a second 45 GPU-hour sweep, and because it
    # calls the same evaluate() as every other row in this project, the numbers cannot drift from the main path.
    #
    # The unit this produces is (held-out pair, donor dataset), which is what makes the phylogeny question
    # answerable: the comparison between donors happens WITHIN one held-out pair, so the modification, the
    # number of positives and the difficulty of that test set are identical across the donors being compared.
    # The earlier between-pair version of this question (figure 3c) was confounded by dataset size and found
    # nothing until size was partialled out.
    if not (OUT / "model.pt").exists():
        raise SystemExit(f"--score_heads: {OUT} has no model.pt -- give the flags of a finished run")
    if not holdout:
        raise SystemExit("--score_heads: these flags hold nothing out, so there is nothing to score")
    blob = torch.load(OUT / "model.pt", map_location=DEVICE, weights_only=False)
    model = build_model().to(DEVICE)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    rows = []
    for d in holdout:
        r = evaluate(model, d, d, NAME + "_xmod", 0)
        r["donor"] = ""
        rows.append(r)
        for src in [s for s in names if MOD[s] == MOD[d]]:
            r = evaluate(model, d, src, NAME + "_xhead", 0)
            r["donor"] = src
            rows.append(r)
        pd.DataFrame(rows).to_csv(OUT / "cross_heads.csv", index=False)
    n_don = len(rows) - len(holdout)
    log(f"cross_heads.csv: {len(holdout)} held-out pair(s), {n_don} (pair, donor) rows, "
        f"{n_don / max(len(holdout), 1):.1f} donors per pair")
    raise SystemExit(0)

rows = []
if args.share == "all":
    model, ep, hist = train_model(names, args.seed, OUT / "ckpt.pt")
    hist.to_csv(OUT / "history.csv", index=False)
    torch.save(dict(state_dict=model.state_dict(), config=CFG, datasets=DATASETS_ALL, species=SPECIES, mods=MODS), OUT / "model.pt")
    if args.encoder == "gatednet":
        with torch.no_grad():
            g = model.gate_value(torch.arange(len(DATASETS_ALL), device=DEVICE)).squeeze(-1).float().cpu().numpy()
        pd.DataFrame(dict(dataset=DATASETS_ALL, species=[ASSEMBLY[d] for d in DATASETS_ALL], modification=[MOD[d] for d in DATASETS_ALL],
                          gate_motif=g.round(4))).to_csv(OUT / "gates.csv", index=False)
    rows += [evaluate(model, d, d, NAME, ep) for d in names]
    # A pair held out by --holdout_datasets is scored with ITS OWN head, which is the point: that head is the
    # fallback the architecture provides for a pair it never trained on, and the two head variants provide
    # different ones. The _xspecies rows below borrow another pair's head instead and answer a different
    # question, so both are written and they are tagged apart.
    for d in holdout_ds:
        r = evaluate(model, d, d, NAME + "_heldout", ep)
        r["base"] = BASE + "_heldout"
        rows.append(r)
    for d in holdout:
        src = source_head(d)
        if src:
            rows.append(evaluate(model, d, src, NAME + "_xspecies", ep))
    if holdout:
        # The held-out pair scored through its OWN head, which is the quantity figure 3b wants: what the model
        # can say about a species it never fitted anything for. For hirm2 no preparation is needed -- the
        # species level and the per-dataset level of a pair that contributed no training pair never receive a
        # gradient, both are zero-initialised, and AdamW's decay keeps a zero row at zero -- so the head reduces
        # to glob + mod exactly. The retired BiLSTM head carried a conditioning embedding that WAS trained for
        # every species and had to be zeroed by hand, which is why this block used to be gated on
        # `CFG.get("hier_head")`. That gate silently skipped the whole block for hirm2 (and the cond_sp line
        # below would have crashed on it, since hirm2 has no conditioning), so the first five hold-out runs of
        # 2026-11-05 produced only the donor-head `_xspecies` rows. Caught by reading the code, not by a test.
        if hasattr(model, "cond_sp"):
            with torch.no_grad():
                for sp in holdout_sp:
                    model.cond_sp.weight[SPECIES.index(sp)] = 0
        # the claim above, measured rather than trusted: a nonzero row here would mean the "glob + mod only"
        # reading of these numbers is wrong, so it is reported in the log of every hold-out run
        for lvl, idx in (("sp_w", [SPECIES.index(s) for s in holdout_sp if s in SPECIES]),
                         ("ds_w", [DATASETS_ALL.index(d) for d in holdout if d in DATASETS_ALL])):
            w = getattr(model, lvl, None)
            if w is not None and idx:
                m = float(w.weight[idx].abs().max())
                log(f"held-out {lvl}: max |w| over the untrained rows = {m:.3e}" + ("" if m == 0 else "  <- NOT zero"))
        for d in holdout:
            r = evaluate(model, d, d, NAME + "_xmod", ep)
            r["base"] = BASE + "_xmod"
            rows.append(r)
else:
    done = pd.read_csv(OUT / "results_partial.csv") if (OUT / "results_partial.csv").exists() else pd.DataFrame()
    rows = done.to_dict("records")
    for d in names:
        if len(done) and d in set(done.dataset):
            continue
        kept = int(KEEP[d].sum()) if KEEP.get(d) is not None else len(D[d]["pos_rows"])
        if kept < 2:
            log(f"{d}: {kept} training pairs left after dedup, no per-dataset model")
            rows.append(dict(dataset=d, assembly=ASSEMBLY[d], modification=MOD[d], model=NAME, base=BASE, fold=args.fold, seed=args.seed,
                             train_pairs=len(D[d]["pos_rows"]), train_pairs_dropped=DROPPED.get(d, 0),
                             test_pos=int(D[d]["test"].label.sum()), test_n=len(D[d]["test"])))
            pd.DataFrame(rows).to_csv(OUT / "results_partial.csv", index=False)
            continue
        model, ep, hist = train_model([d], args.seed, OUT / f"ckpt_{d}.pt", fixed=EPOCHS.get(d, 0))
        rows.append(evaluate(model, d, d, NAME, ep))
        pd.DataFrame(rows).to_csv(OUT / "results_partial.csv", index=False)
        (OUT / f"ckpt_{d}.pt").unlink(missing_ok=True)
pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
(OUT / "ckpt.pt").unlink(missing_ok=True)
log(f"{NAME}: {len(rows)} result rows, done")
