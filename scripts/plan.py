"""Write the command queue of one stage of the paper pipeline, using the result of the earlier stages.

Stages, in order (pipeline.sh walks them; every stage's queue is a plain list of shell commands that any number of
GPU workers may share):

  arch      HPO block 1, 40 trials x (folds 0,1,2 ; seed 0)        token/conv/kernels/lstm/embed/readout/window
  optim     HPO block 2, 30 trials, arch winner fixed              lr/wd/dropout/batch/warmup/schedule/pair_weight
  head      HPO block 3, 24 trials, + optim winner fixed           hier/global/shrinkage/cond
  data      HPO block 4, 12 trials, + head winner fixed            alpha / max_repeat / cap (not the dedup threshold)
  confirm   the combined winner AND the current HiRM baseline, 5 folds x --seeds_confirm each. The winner is kept
            only if its mean validation macro AUPRC beats the baseline by more than one standard error.
  final     the kept configuration on all five folds (80 %%), one run per seed, with the epoch count and the
            thresholds that cv.py derived from the confirm runs; then cv.py over everything.
  ablation  one arm per switched-off component, 5 folds x --seeds_abl, scored out-of-fold (test stays untouched).
  baselines the comparison methods on exactly PanRM's grid: 5 folds x --seeds_confirm per fold, cv.py pools those
            held-out predictions into one out-of-fold epoch count and threshold per dataset, then --seeds runs of the
            80 %% model use them and cv.py --full writes the same summary as runs_h/P/cv_final. (This replaces an
            earlier design that compared on the 80 %% model alone because the foundation-model feature stores only
            covered fold 0; rnafm_extract.py --reuse rebuilt all five stores for folds -1 and 0-4 on 2026-10-28,
            so that restriction is gone.) The two fine-tuned foundation models are left out of the automated stage
            and their existing single runs stand, so they are the one row of the table not on this grid.

usage: python plan.py STAGE [--queue queue] [--runs runs_h/P] [--study runs_h/HPO2]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["arch", "optim", "head", "data", "confirm", "final", "ablation", "baselines",
                                  "holdout"])
ap.add_argument("--queue", default="queue")
ap.add_argument("--runs", default="runs_h/P")
ap.add_argument("--study", default="runs_h/HPO2")
ap.add_argument("--data", default="prep_h")
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--seeds", default="0,1,2", help="seeds of the final 80 %% model and of the baselines")
ap.add_argument("--seeds_confirm", default="0,1",
                help="seeds per fold in the confirm stage: this one decision picks the final model, and the paired\n                     winner-vs-baseline difference has a standard error of 0.0070 at one seed, 0.0049 at two")
ap.add_argument("--holdout", default="mm10,rn6,sacCer3,BDGP6,TAIR10",
                help="cross-species holdout: train with the species' datasets removed, then score them through the\n"
                     "                     modification-level head. hg38 is left out of the default because dropping it\n"
                     "                     also removes the only m7G dataset, which confounds the species effect")
ap.add_argument("--seeds_abl", default="0",
                help="seeds per fold of an ablation arm. One is enough: five folds give a standard error of 0.0059\n                     on the macro score, and the primary statistic of the table is the paired per-dataset\n                     comparison over 88 datasets, which is far more powerful than the macro mean")
a = ap.parse_args()
Q, R, ST = Path(a.queue), Path(a.runs), Path(a.study)
Q.mkdir(parents=True, exist_ok=True)
PY_ = "$PY"                                       # work.sh exports the interpreter
TRAIN = f"{PY_} -u scripts/panrm_train.py --data {a.data}"
DEDUP = "runs_h/E1/dedup_cnnbilstm_all_pair_f{fold}_88ds.pt"
BLOCKS = dict(arch=(40, 2), optim=(30, 2), head=(24, 2), data=(12, 2))      # (total trials, trials per queue line)
# data has 12 trials, not 20: the dedup threshold left the search space (it is the leakage control, not a
# hyper-parameter) and E14's sweep already localises alpha at 0.6 on validation, so three dimensions remain
# what each block keeps fixed because it does not search it: the hierarchical head and the cosine recipe are the best
# configuration known before this search (E12 / E23), so a block is never optimised on top of a worse baseline
BASE = dict(arch="--hier_head --alpha 0.6 --cosine", optim="--hier_head --alpha 0.6",
            head="--alpha 0.6", data="")
ORDER = ["arch", "optim", "head", "data"]
FOLDS = [int(x) for x in a.folds.split(",")]
SEEDS = [int(x) for x in a.seeds.split(",")]
SEEDS_CONFIRM = [int(x) for x in a.seeds_confirm.split(",")]
SEEDS_ABL = [int(x) for x in a.seeds_abl.split(",")]


def cache_flag(args_, fold):
    """the shared dedup cache is only valid while the mismatch threshold is the 8 it was built with"""
    toks = args_.split()
    mm = int(toks[toks.index("--dedup_max_mismatch") + 1]) if "--dedup_max_mismatch" in toks else 8
    return f" --dedup_cache_from {DEDUP.format(fold=fold)}" if mm == 8 else ""


def write(lines):
    f = Q / f"{a.stage}.txt"
    f.write_text("".join(l.rstrip() + "\n" for l in lines))
    print(f"{f}: {len(lines)} commands")


def best_json(block):
    """resolved winner of a finished block, via hpo.py --best"""
    out = Q / f"best_{block}.json"
    cmd = [sys.executable, "scripts/hpo.py", "--study", str(ST / block), "--block", block, "--best", "--json", str(out)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def fixed_up_to(block):
    """the winners of every block before `block`, merged, written as the --fixed file of the next HPO block"""
    merged = {}
    for b in ORDER[:ORDER.index(block)]:
        merged.update(best_json(b))
    f = Q / f"fixed_{block}.json"
    f.write_text(json.dumps(merged, indent=1))
    return merged, f


# ---- HPO blocks ----------------------------------------------------------------------------------------------------
if a.stage in BLOCKS:
    total, per_line = BLOCKS[a.stage]
    fixed_arg = ""
    if a.stage != "arch":
        _, f = fixed_up_to(a.stage)
        fixed_arg = f" --fixed {f}"
    lines = []
    for i in range(total // per_line):
        lines.append(f"{PY_} -u scripts/hpo.py --study {ST / a.stage} --block {a.stage} --trials {per_line}"
                     f" --folds 0 1 2 --seeds 0 --sampler_seed {i} --base '{BASE[a.stage]}'{fixed_arg}")
    write(lines)
    sys.exit(0)

# ---- the two configurations that go into confirm --------------------------------------------------------------------
BASELINE = "--hier_head --sampling temp --alpha 0.6 --cosine"   # the best configuration known before the search
                                                                # (E23 m_rec: E14 hier_temp06 at the cosine recipe),
                                                                # so the search is never confirmed against a
                                                                # handicapped reference


def winner_args():
    """every block winner as one argument string, using hpo.py's own flag mapping. A setting the search never looked
    at keeps its baseline value here; a setting a block did search comes only from that block's winner, so the
    schedule, the head and alpha are never specified twice with different values."""
    ran = [b for b in ORDER if (ST / b / "journal.log").exists()]
    parts = ["--sampling temp"]
    if "head" not in ran:
        parts.append("--hier_head")
    if "data" not in ran:
        parts.append("--alpha 0.6")
    if "optim" not in ran:
        parts.append("--cosine")
    for b in ran:
        r = subprocess.run([sys.executable, "scripts/hpo.py", "--study", str(ST / b), "--block", b, "--best"],
                           check=True, capture_output=True, text=True)
        parts.append(r.stdout.strip())
    return " ".join(p for p in parts if p)


if a.stage == "confirm":
    arms = dict(baseline=BASELINE, winner=winner_args())
    (Q / "confirm_arms.json").write_text(json.dumps(arms, indent=1))
    lines = []
    for name, args_ in arms.items():
        for fold in FOLDS:
            for seed in SEEDS_CONFIRM:
                lines.append(f"{TRAIN} --out {R / 'confirm'} --tag {name} --fold {fold} --seed {seed} "
                             f"--epochs 40 --patience 10 {args_}{cache_flag(args_, fold)}")
    write(lines)
    sys.exit(0)

# ---- final: 80 %% runs of the kept configuration, then cv.py ---------------------------------------------------------
if a.stage == "final":
    arms = json.loads((Q / "confirm_arms.json").read_text())
    import pandas as pd
    picked, scores = "baseline", {}
    for name in arms:
        v = [pd.read_csv(p / "history.csv").val_macro_auprc.max()
             for p in sorted((R / "confirm").glob(f"cnnbilstm_all_pair_{name}_f*_s*")) if (p / "history.csv").exists()]
        scores[name] = (float(pd.Series(v).mean()), float(pd.Series(v).sem()), len(v)) if v else (float("nan"), float("nan"), 0)
    b, w = scores["baseline"], scores["winner"]
    if w[2] and b[2] and w[0] > b[0] + max(b[1], w[1]):
        picked = "winner"
    (Q / "final_choice.json").write_text(json.dumps(dict(picked=picked, scores=scores), indent=1))
    print(f"confirm: baseline {b[0]:.4f}+-{b[1]:.4f} ({b[2]} runs), winner {w[0]:.4f}+-{w[1]:.4f} ({w[2]} runs) -> {picked}")
    cv = R / "confirm" / f"cv_{picked}"
    folds = " ".join(str(p) for p in sorted((R / "confirm").glob(f"cnnbilstm_all_pair_{picked}_f[0-9]_s*")))
    # these steps feed each other, so they go into ONE queue line: one worker runs them in order
    steps = [f"{PY_} -u scripts/cv.py --folds {folds} --out {cv}"]
    for seed in SEEDS:                     # the 80 %% model keeps three seeds: it is the number the paper reports
        steps.append(f"EP=$({PY_} -c \"import pandas;print(int(pandas.read_csv('{cv}/best_epochs.csv')['median'].median()))\") && "
                     f"{TRAIN} --out {R / 'final'} --tag {picked} --fold -1 --seed {seed} --fixed_epochs $EP "
                     f"--thresholds {cv}/oof_thresholds.csv {arms[picked]}{cache_flag(arms[picked], 'full')}")
    steps.append(f"{PY_} -u scripts/cv.py --folds {folds} --full " +
                 " ".join(f"{R / 'final'}/cnnbilstm_all_pair_{picked}_ffull_s{s}" for s in SEEDS) + f" --out {R / 'cv_final'}")
    write([" && ".join(steps)])
    sys.exit(0)

# ---- ablation: one arm per component of the FINAL configuration, scored out-of-fold -----------------------------------
def opt_of(args_, flag, default=None):
    toks = args_.split()
    return toks[toks.index(flag) + 1] if flag in toks else default


def without(args_, flag, nargs=1):
    toks = args_.split()
    if flag not in toks:
        return None
    i = toks.index(flag)
    return " ".join(toks[:i] + toks[i + 1 + (nargs - 1):])


def ablation_arms(base):
    """Every arm is one component of `base` switched off, derived from `base` itself: an arm that would not change
    anything (a component the final configuration does not have) is left out instead of silently testing nothing."""
    arms, ro = {}, [r for r in opt_of(base, "--readout", "attn,centre,max").split(",") if r]
    for c in ro:                                        # drop one pooling at a time
        if len(ro) > 1:
            arms[f"ro_no_{c}"] = f"{base} --readout " + ",".join(x for x in ro if x != c)
    if ro != ["centre"]:
        arms["ro_centre_only"] = f"{base} --readout centre"
    cond = opt_of(base, "--cond", "ds,sp,mod")
    arms["cond_none" if cond != "none" else "cond_all"] = f"{base} --cond " + ("none" if cond != "none" else "ds,sp,mod")
    for flag, nargs, name in (("--head_global", 0, "head_no_global"), ("--hier_head", 0, "head_flat"),
                              ("--head_wd_ds", 1, "no_shrinkage_ds"), ("--head_wd_mod", 1, "no_shrinkage_mod")):
        cut = without(base, flag, 1 + nargs)
        if cut is not None:
            arms[name] = cut
    if "--no_head_ds" not in base:
        arms["head_no_ds"] = f"{base} --no_head_ds"
    if float(opt_of(base, "--pair_weight", "1.0")) > 0:
        arms["loss_bce"] = f"{base} --pair_weight 0"
    win = int(opt_of(base, "--window", "0"))
    for w in (0, 501, 201):                             # 0 = the whole 1001 nt window
        if w != win:
            arms[f"window_{w or 1001}"] = (without(base, "--window", 2) or base) + ("" if w == 0 else f" --window {w}")
    if opt_of(base, "--sampling", "temp") == "temp":
        arms["sampling_cap"] = f"{base} --sampling cap"
    arms["no_ctx_match"] = f"{base} --no_context_match"
    arms["no_dedup_self"] = f"{base} --no_dedup_self"
    arms["no_dedup"] = f"{base} --no_dedup"
    if int(opt_of(base, "--lstm_layers", "2")) > 1:
        arms["lstm_1layer"] = f"{base} --lstm_layers 1"
    if len(opt_of(base, "--conv_kernels", "3,7,11").split(",")) > 1:
        arms["conv_single"] = f"{base} --conv_kernels 7"
    arms["share_none"] = f"{base} --share none"
    return arms


if a.stage == "ablation":
    choice = json.loads((Q / "final_choice.json").read_text())
    base = json.loads((Q / "confirm_arms.json").read_text())[choice["picked"]]
    arms = ablation_arms(base)
    (Q / "ablation_arms.json").write_text(json.dumps(arms, indent=1))
    lines = []
    for name, args_ in arms.items():
        reuse = name not in ("no_ctx_match", "no_dedup_self", "no_dedup")
        folds, seeds = FOLDS, SEEDS_ABL          # share_none trains 88 models per run and so costs ~39 min
                                                # against ~8, but an arm on one fold cannot be put in the same
                                                # table as arms on five, so it pays the full five folds too
        for fold in folds:
            for seed in seeds:
                lines.append(f"{TRAIN} --out {R / 'ablation'} --tag {name} --fold {fold} --seed {seed} "
                             f"--epochs 40 --patience 10 {args_}" + (cache_flag(args_, fold) if reuse else ""))
    write(lines)


# ---- holdout: can the shared trunk reach a species it never saw? ----------------------------------------------------
# panrm_train.py already implements this: --holdout_species drops those datasets from the trained heads, then scores
# them with the species embedding zeroed, so the prediction comes from the encoder and the modification head alone
# (the "_xmod" rows of results.csv). The dedup cache is reused: the 41 nt cores and the mismatch threshold do not
# change, so the mask of every dataset that is still trained is identical. A held-out dataset builds no pairs at all,
# which is why panrm_train.py skips it in the cache's length check rather than rejecting the whole cache.
if a.stage == "holdout":
    choice = json.loads((Q / "final_choice.json").read_text())
    base = json.loads((Q / "confirm_arms.json").read_text())[choice["picked"]]
    species = [s for s in a.holdout.split(",") if s]
    (Q / "holdout_species.json").write_text(json.dumps(species, indent=1))
    lines = []
    for sp in species:
        for fold in FOLDS:
            for seed in SEEDS_ABL:
                lines.append(f"{TRAIN} --out {R / 'holdout'} --tag {sp} --fold {fold} --seed {seed} "
                             f"--epochs 40 --patience 10 --holdout_species {sp} {base}"
                             + cache_flag(base, fold))
    write(lines)


# ---- baselines: the comparison table, 80 %% models scored once on the test part ----------------------------------------
# table row -> the encoder, a precomputed-feature directory ("" = raw sequence), the method's own published
# hyper-parameters, and its sharing regime. "all" is PanRM's regime (one shared trunk, one output unit per dataset);
# "none" trains 88 independent models, which is how most of these methods publish. Both regimes appear where the
# comparison needs them: the ablation measured the **regime itself** at 0.14 macro AUPRC, seven times every
# architectural component put together, so a table that mixes regimes cannot separate the encoder from the sharing.
# The earlier version of this dict listed only the five precomputed-feature encoders, which is why EvoRMD, RNA-ModX
# and YModPred -- published methods already implemented as panrm_train.py encoders -- were missing from the stage
# altogether: they are neither a --features directory nor a baselines.py --models entry, so both enumerations
# skipped them. EvoRMD has no "none" row because 88 independent RNA-FM models per run is not affordable.
BASELINES = {
    "rnafm":      dict(enc="rnafm",      feats="prep_h/rnafm",         args="", share="all"),
    "splicebert": dict(enc="splicebert", feats="prep_h/fm_splicebert", args="", share="all"),
    "hyenadna":   dict(enc="hyenadna",   feats="prep_h/fm_hyenadna",   args="", share="all"),
    "dnabert2":   dict(enc="dnabert2",   feats="prep_h/fm_dnabert2",   args="", share="all"),
    "ntv3":       dict(enc="ntv3",       feats="prep_h/fm_ntv3",       args="", share="all"),
    "multirm":       dict(enc="multirm",   feats="", share="all",
                          args="--w2v assets/embeddings_12RM.pkl --window 51 --batch_pairs 256"),
    "transrnam":     dict(enc="transrnam", feats="", share="all",       # batch set by memory, not by the method:
                          args="--w2v assets/embeddings_12RM.pkl --window 601 "   # 599 tokens of 6-head attention peak
                               "--batch_pairs 64 --predict_batch 512"),          # at 3.1 GB here, 36 s/epoch measured
    "evormd":        dict(enc="evormd",    feats="", share="all",  args="--evormd_window 41 --batch_pairs 128"),
    "rnamodx":       dict(enc="rnamodx",   feats="", share="all",  args="--window 101 --batch_pairs 500"),
    "ymodpred":      dict(enc="ymodpred",  feats="", share="all",  args="--window 601 --batch_pairs 128 --dropout 0.2"),
    "rnamodx_none":  dict(enc="rnamodx",   feats="", share="none", args="--window 101 --batch_pairs 500"),
    "ymodpred_none": dict(enc="ymodpred",  feats="", share="none", args="--window 601 --batch_pairs 128 --dropout 0.2"),
    # the user asked on 2026-10-29 for every method that *can* run both regimes to run both, cost no object, so the
    # table is a full 2 x N and the sharing effect is measured per encoder instead of being read off PanRM alone.
    # Only ctx_lr and kmer_lr are left at one regime, and not for cost: their featuriser (baselines.py `features()`)
    # is parameter-free, so there is no learned representation to share. Their only parameters are the regression
    # coefficients, which already *are* the per-dataset head, so "shared" would mean one global coefficient vector,
    # i.e. no per-dataset head at all -- a different axis, and one the ablation already measures as `head_no_ds`.
    # A --share none row that reads precomputed features MUST keep --dedup_cache_from: dedup() compares 41 nt
    # sequence cores, and with --features fetch() hands it feature vectors, which dies in a CUDA device-side assert.
    "rnafm_none":      dict(enc="rnafm",      feats="prep_h/rnafm",         args="", share="none"),
    "splicebert_none": dict(enc="splicebert", feats="prep_h/fm_splicebert", args="", share="none"),
    "hyenadna_none":   dict(enc="hyenadna",   feats="prep_h/fm_hyenadna",   args="", share="none"),
    "dnabert2_none":   dict(enc="dnabert2",   feats="prep_h/fm_dnabert2",   args="", share="none"),
    "ntv3_none":       dict(enc="ntv3",       feats="prep_h/fm_ntv3",       args="", share="none"),
    "cnnbase":         dict(enc="cnnbase",    feats="", args="", share="all"),
    "cnnbase_none":    dict(enc="cnnbase",    feats="", args="", share="none"),
    "multirm_none":    dict(enc="multirm",   feats="", share="none",
                            args="--w2v assets/embeddings_12RM.pkl --window 51 --batch_pairs 256"),
    "transrnam_none":  dict(enc="transrnam", feats="", share="none",
                            args="--w2v assets/embeddings_12RM.pkl --window 601 "
                                 "--batch_pairs 64 --predict_batch 512"),
    "evormd_none":     dict(enc="evormd",    feats="", share="none", args="--evormd_window 41 --batch_pairs 128"),
    # pairnet and gatednet are this project's own earlier architectures, not methods anyone else published, so the
    # user dropped them from the comparison on 2026-10-28 (they were also the two most expensive lines, 14 GPU-h of
    # the 34). Their fold-0 runs stay in runs_h/E4 if the history is ever wanted; they are not retrained.
}

if a.stage == "baselines":
    # Every baseline gets the SAME treatment as PanRM's own 80 % model, so the comparison table is symmetric:
    # per-fold runs (5 folds x 2 seeds, exactly PanRM's confirm grid) -> cv.py pools their held-out predictions into
    # one out-of-fold threshold and epoch per dataset -> the 80 % runs (3 seeds) use those, not a fold-0 split ->
    # cv.py again, with --full, writes the same cv_summary.csv / test_per_dataset.csv as runs_h/P/cv_final.
    # Each method's steps feed each other, so one method = ONE queue line that a single worker runs in order.
    # What stays asymmetric and is disclosed in the paper: only PanRM was tuned (106 HPO trials); every baseline
    # runs at its published configuration, which is the point of comparing against it.
    lines, cvroot = [], R / "baselines" / "cv"
    for row, b in BASELINES.items():
        enc, share = b["enc"], b["share"]
        # --share is omitted for "all" because that is panrm_train.py's default, which keeps the five
        # precomputed-feature lines byte-identical to the queue that is already running against this state directory
        feat_arg = (f" --features {b['feats']}" if b["feats"] else "") + (f" {b['args']}" if b["args"] else "") \
                   + ("" if share == "all" else f" --share {share}")
        cv, glob = cvroot / row, f"{R / 'baselines'}/{enc}_{share}_pair_f[0-9]_s*"
        steps = [f"{TRAIN} --out {R / 'baselines'} --encoder {enc} --fold {fold} --seed {seed} "
                 f"--epochs 40 --patience 10{feat_arg} --dedup_cache_from {DEDUP.format(fold=fold)}"
                 for fold in FOLDS for seed in SEEDS_CONFIRM]
        steps.append(f"{PY_} -u scripts/cv.py --folds {glob} --out {cv}")
        for seed in SEEDS:
            steps.append(f"EP=$({PY_} -c \"import pandas;print(int(pandas.read_csv('{cv}/best_epochs.csv')['median'].median()))\") && "
                         f"{TRAIN} --out {R / 'baselines'} --encoder {enc} --fold -1 --seed {seed} --fixed_epochs $EP "
                         f"--thresholds {cv}/oof_thresholds.csv{feat_arg} --dedup_cache_from {DEDUP.format(fold='full')}")
        steps.append(f"{PY_} -u scripts/cv.py --folds {glob} --full "
                     + " ".join(f"{R / 'baselines'}/{enc}_{share}_pair_ffull_s{seed}" for seed in SEEDS)
                     + f" --out {cvroot / (row + '_final')}")
        lines.append(" && ".join(steps))
    # the classical and published baselines: baselines.py trains one model per dataset, so --models splits them into
    # one queue line each. multirm and transrnam need MultiRM's 3-mer Word2Vec, which lives in assets/.
    for mdl in ["ctx_lr", "kmer_lr", "cnn", "multirm", "transrnam"]:
        w2v = " --w2v assets/embeddings_12RM.pkl" if mdl in ("multirm", "transrnam") else ""
        cv, glob = cvroot / mdl, f"{R / 'baselines'}/{mdl}_f[0-9]_s*"
        B = f"{PY_} -u scripts/baselines.py --data {a.data} --out {R / 'baselines'} --models {mdl}{w2v}"
        steps = [f"{B} --fold {fold} --seed {seed} --dedup_cache {DEDUP.format(fold=fold)}"
                 for fold in FOLDS for seed in SEEDS_CONFIRM]
        steps.append(f"{PY_} -u scripts/cv.py --folds {glob} --out {cv}")
        steps += [f"{B} --fold -1 --seed {seed} --oof_dir {cvroot} --dedup_cache {DEDUP.format(fold='full')}"
                  for seed in SEEDS]
        steps.append(f"{PY_} -u scripts/cv.py --folds {glob} --full "
                     + " ".join(f"{R / 'baselines'}/{mdl}_ffull_s{seed}" for seed in SEEDS)
                     + f" --out {cvroot / (mdl + '_final')}")
        lines.append(" && ".join(steps))
    write(lines)
