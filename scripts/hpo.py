"""Hyper-parameter search for HiRM (Optuna TPE), scored by validation macro AUPRC only: the test part is never read.

A trial trains one model per (fold, seed) in --folds x --seeds and is scored by the MEAN of their best validation
macro AUPRC. One run of one fold has a standard deviation of 0.013 on that score, so a single run cannot separate
configurations that differ by less. Fold spread (0.0131) and seed spread (0.0111) are about equal here, so three runs
of any mix bring the standard error to ~0.006 and fifteen to ~0.003 -- choose --folds/--seeds accordingly.

Search space, one block at a time (coordinate descent: fix the winner of a block before opening the next), so TPE
works in 4-7 dimensions instead of 20:
  arch   token_dim, conv_channels, conv_kernels, lstm_hidden, lstm_layers, embed_dim, readout, window
  optim  lr, weight_decay, dropout, batch_pairs, warmup_steps, schedule, pair_weight
  head   hier_head, head_global, head_wd_mod, head_wd_ds, cond
  data   alpha, max_repeat, max_pairs_per_dataset   (the dedup threshold is NOT searched: see space())
Fixed in every trial: the homology split, the pair loss, the dedup cache of E1 (same pairs for every configuration).
A block reads the winners of the earlier blocks from --fixed (JSON), so they are part of every trial.

    python hpo.py --study runs_h/HPO2/arch --block arch --trials 40 --folds 0 --seeds 0 1 2
    python hpo.py --study runs_h/HPO2/arch --best                    # the winning arguments, for --fixed of the next block
                                                                     # (one-SE rule: cheapest arm of the statistical tie)
    python hpo.py --study runs_h/HPO2/arch --confirm 5 --folds 0 1 2 3 4 --seeds 0 1 2   # re-score the top 5 fully
Several workers may share one study (journal file); start one job per GPU stream.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import optuna
import pandas as pd
from optuna.storages import JournalStorage
try:
    from optuna.storages.journal import JournalFileBackend
except ImportError:                                   # optuna < 4
    from optuna.storages import JournalFileStorage as JournalFileBackend

p = argparse.ArgumentParser()
p.add_argument("--study", required=True)
p.add_argument("--encoder", default="cnnbilstm", choices=["cnnbilstm", "hirm2"],
               help="which architecture the blocks search: cnnbilstm is the retired BiLSTM, hirm2 the "
                    "bidirectional state-space trunk with the four-level head")
p.add_argument("--block", default="arch", choices=["arch", "optim", "head", "data"])
p.add_argument("--trials", type=int, default=40)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--patience", type=int, default=10)
p.add_argument("--folds", type=int, nargs="+", default=[0])
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--data", default="prep_h")
p.add_argument("--dedup", default="runs_h/E1/dedup_cnnbilstm_all_pair_f{fold}_88ds.pt")
p.add_argument("--fixed", default="", help="JSON of arguments fixed in every trial (the winners of earlier blocks)")
p.add_argument("--base", default="--hier_head --alpha 0.6 --cosine",
               help="arguments every trial of this block gets on top of --fixed: the known-good recipe for the "
                    "settings this block does not search (the head and the schedule for the arch block, ...)")
p.add_argument("--best", action="store_true", help="print the best trial's arguments and exit")
p.add_argument("--json", default="", help="with --best: also write the resolved arguments to this JSON file")
p.add_argument("--one_se", type=float, default=0.0131,
               help="one-standard-error rule for --best: the measured one-run total sd of this pipeline (0.0131, "
                    "runs_h/E20_seeds). Every COMPLETE trial scoring within sd/sqrt(n_runs) of the top is tied with "
                    "it, and the cheapest of those (measured median s/epoch) is selected. 0 = plain argmax.")
p.add_argument("--cost_margin", type=float, default=0.15,
               help="with --one_se: a tied trial is only preferred over the top-scoring one when it is at least "
                    "this fraction cheaper per epoch. Without it the tie-break is decided by measurement jitter in "
                    "blocks where every candidate costs the same (optim, head: 24-26 s/epoch), which trades real "
                    "score for nothing. 0 = always take the cheapest of the tie set.")
p.add_argument("--sampler_seed", type=int, default=0, help="TPE seed; give every parallel worker its own")
p.add_argument("--confirm", type=int, default=0, help="re-score the top N trials with the given --folds/--seeds")
p.add_argument("--confirm_shard", default="", help="i/n -- confirm only every n-th of the top N, so several "
                                                   "workers can share one confirm pass (it is otherwise serial)")
args = p.parse_args()
OUT = Path(args.study)
OUT.mkdir(parents=True, exist_ok=True)
FIXED = json.loads(Path(args.fixed).read_text()) if args.fixed and Path(args.fixed).exists() else (json.loads(args.fixed) if args.fixed else {})
storage = JournalStorage(JournalFileBackend(str(OUT / "journal.log")))
study = optuna.create_study(study_name=f"hirm_{args.block}", storage=storage, direction="maximize",
                            load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=args.sampler_seed, n_startup_trials=10))

# the current HiRM, enqueued as trial 0 of every block so each block has its baseline
CURRENT_BILSTM = dict(arch=dict(token_dim=16, conv_channels=64, conv_kernels="3,7,11", lstm_hidden=128, lstm_layers=2,
                         embed_dim=128, readout="attn,centre,max", window=0),
               optim=dict(lr=1e-3, weight_decay=0.01, dropout=0.3, batch_pairs=256, warmup_steps=200,
                          schedule="constant", pair_weight=1.0),
               head=dict(head="hier", head_wd_mod=0.01, head_wd_ds=0.01, cond="ds,sp,mod"),
               data=dict(alpha=0.6, max_repeat=4.0, max_pairs_per_dataset=30000))

# hirm2's own baseline for each block: the retired winner's settings where they transfer, the encoder's defaults
# where they do not. Enqueued as trial 0 so every block is read against a configuration we can already reason
# about, exactly as CURRENT_BILSTM was for the BiLSTM.
CURRENT_HIRM2 = dict(arch=dict(token_dim=32, conv_channels=32, conv_kernels="3,7,11,21", ssm_hidden=128,
                               ssm_layers=2, ssm_state=64, embed_dim=64, readout="centre,max", window=201),
                     optim=dict(lr=1.8725e-3, weight_decay=0.0449, dropout=0.2527, batch_pairs=512,
                                warmup_steps=1000, schedule="wsd", pair_weight=0.3572),
                     head=dict(head2="sp+proto", head_wd_mod=0.0164, head_wd_sp=0.08, head_wd_ds=0.1719,
                               proto_kappa=256),
                     data=dict(alpha=0.5488, max_repeat=4.0, max_pairs_per_dataset=10000))
CURRENT = CURRENT_HIRM2 if args.encoder == "hirm2" else CURRENT_BILSTM


def space_hirm2(trial):
    """The same four blocks, for the state-space trunk and the four-level head.

    arch  swaps lstm_hidden/lstm_layers for ssm_hidden/ssm_layers/ssm_state and drops the attention readouts,
          which the trunk does not implement -- the retired search had already found plain `centre` and
          `centre,max` ahead of every attention variant, so nothing is given up. `window` includes 0, the full
          1001 nt: the BiLSTM was penalised there because it scans step by step, while an S4D layer is an FFT
          convolution at O(L log L), so the old winner's 201 must not be carried over as if it were free.
    head  no longer searches `cond` -- the conditioning embeddings are gone from the model. What it searches
          instead is which levels the head keeps (species on or off; the per-dataset level as a learned linear
          residual, as a prototype, or absent) and the weight decay of each level.
    optim, data are unchanged: they do not touch the architecture.
    """
    if args.block == "arch":
        return dict(token_dim=trial.suggest_categorical("token_dim", [8, 16, 32]),
                    conv_channels=trial.suggest_categorical("conv_channels", [32, 64, 96, 128]),
                    conv_kernels=trial.suggest_categorical("conv_kernels", ["3,7,11", "3,5,7", "5,11,21", "3,7,11,21", "7"]),
                    ssm_hidden=trial.suggest_categorical("ssm_hidden", [64, 96, 128, 192]),
                    ssm_layers=trial.suggest_categorical("ssm_layers", [1, 2, 3, 4]),
                    ssm_state=trial.suggest_categorical("ssm_state", [16, 32, 64, 128]),
                    embed_dim=trial.suggest_categorical("embed_dim", [64, 128, 192, 256]),
                    readout=trial.suggest_categorical("readout", ["centre", "centre,max", "centre,mean", "centre,max,mean"]),
                    window=trial.suggest_categorical("window", [201, 501, 0]))
    if args.block == "optim":
        return dict(lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
                    weight_decay=trial.suggest_float("weight_decay", 1e-3, 0.1, log=True),
                    dropout=trial.suggest_float("dropout", 0.1, 0.5),
                    batch_pairs=trial.suggest_categorical("batch_pairs", [128, 256, 512]),
                    warmup_steps=trial.suggest_categorical("warmup_steps", [100, 200, 500, 1000]),
                    schedule=trial.suggest_categorical("schedule", ["constant", "cosine", "wsd"]),
                    pair_weight=trial.suggest_float("pair_weight", 0.0, 2.0))
    if args.block == "head":
        return dict(head2=trial.suggest_categorical("head2", ["sp+proto", "sp+ds", "sp+none", "proto", "ds"]),
                    head_wd_mod=trial.suggest_float("head_wd_mod", 1e-3, 0.1, log=True),
                    head_wd_sp=trial.suggest_float("head_wd_sp", 1e-3, 1.0, log=True),
                    head_wd_ds=trial.suggest_float("head_wd_ds", 1e-3, 1.0, log=True),
                    proto_kappa=trial.suggest_categorical("proto_kappa", [16, 64, 256, 1024]))
    return dict(alpha=trial.suggest_float("alpha", 0.2, 1.0),
                max_repeat=trial.suggest_categorical("max_repeat", [2.0, 4.0, 8.0]),
                max_pairs_per_dataset=trial.suggest_categorical("max_pairs_per_dataset", [10000, 30000, 100000]))


def space(trial):
    if args.encoder == "hirm2":
        return space_hirm2(trial)
    if args.block == "arch":
        return dict(token_dim=trial.suggest_categorical("token_dim", [8, 16, 32]),
                    conv_channels=trial.suggest_categorical("conv_channels", [32, 64, 96, 128]),
                    conv_kernels=trial.suggest_categorical("conv_kernels", ["3,7,11", "3,5,7", "5,11,21", "3,7,11,21", "7"]),
                    lstm_hidden=trial.suggest_categorical("lstm_hidden", [64, 128, 192, 256]),
                    lstm_layers=trial.suggest_categorical("lstm_layers", [1, 2, 3]),
                    embed_dim=trial.suggest_categorical("embed_dim", [64, 128, 192, 256]),
                    readout=trial.suggest_categorical("readout", ["centre", "attn,centre,max", "attnmod,centre", "centre,max", "attnmod"]),
                    window=trial.suggest_categorical("window", [201, 501, 0]))
    if args.block == "optim":
        return dict(lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
                    weight_decay=trial.suggest_float("weight_decay", 1e-3, 0.1, log=True),
                    dropout=trial.suggest_float("dropout", 0.1, 0.5),
                    # 1024 pairs (2048 rows) needs about 39 GB and does not fit beside a second stream on one
                    # GPU; 512 was the winner of the earlier search anyway
                    batch_pairs=trial.suggest_categorical("batch_pairs", [128, 256, 512]),
                    warmup_steps=trial.suggest_categorical("warmup_steps", [100, 200, 500, 1000]),
                    schedule=trial.suggest_categorical("schedule", ["constant", "cosine", "wsd"]),
                    pair_weight=trial.suggest_float("pair_weight", 0.0, 2.0))
    if args.block == "head":
        return dict(head=trial.suggest_categorical("head", ["hier", "hier+global", "flat"]),
                    head_wd_mod=trial.suggest_float("head_wd_mod", 1e-3, 0.1, log=True),
                    head_wd_ds=trial.suggest_float("head_wd_ds", 1e-3, 1.0, log=True),
                    cond=trial.suggest_categorical("cond", ["none", "ds,sp,mod", "mod", "ds"]))
    # dedup_max_mismatch is deliberately NOT searched. It is the leakage control, not a performance knob: a looser
    # threshold keeps near-duplicate training pairs, and because validation shares the homology structure of the
    # training folds, that raises the validation score while weakening the very guarantee the split exists for.
    # It stays at 8, and sensitivity.py reports how the results move with it.
    return dict(alpha=trial.suggest_float("alpha", 0.2, 1.0),
                max_repeat=trial.suggest_categorical("max_repeat", [2.0, 4.0, 8.0]),
                max_pairs_per_dataset=trial.suggest_categorical("max_pairs_per_dataset", [10000, 30000, 100000]))


FLAGS = {"schedule": {"constant": [], "cosine": ["--cosine"], "wsd": ["--wsd", "0.2"]},
         "head": {"hier": ["--hier_head"], "hier+global": ["--hier_head", "--head_global"], "flat": []},
         # hirm2: the global and modification levels are always present; what varies is the species level and
         # how the per-dataset level is expressed. "none" drops it entirely, which is the arm that says whether
         # anything dataset-specific is worth having at all.
         "head2": {"sp+proto": ["--proto"], "sp+ds": [], "sp+none": ["--no_head_ds"],
                   "proto": ["--proto", "--no_head_sp"], "ds": ["--no_head_sp"]}}


def to_args(h):
    out = []
    for k, v in h.items():
        if k in FLAGS:
            out += FLAGS[k][v]
        elif k == "window" and not v:
            continue
        else:
            out += [f"--{k}", str(v)]
    return out


def epoch_sec(number):
    """measured median wall-clock seconds per epoch of a trial, over its fold runs; nan if no history survives"""
    tag = f"{args.block}{number:03d}"
    got = []
    for r in sorted((Path(args.study) / "runs").glob(f"{args.encoder}_all_pair_{tag}_f*_s*")):
        try:
            got.append(float(pd.read_csv(r / "history.csv")["sec"].median()))
        except Exception:                             # run killed before it wrote a row
            pass
    return float(pd.Series(got).median()) if got else float("nan")


if args.best:
    # One-standard-error rule (Breiman et al. 1984): the threshold is this pipeline's own measured noise, fixed
    # before the search, NOT a spread estimated from the trials being compared. Among the trials it cannot separate
    # from the top one, take the cheapest -- otherwise the search locks the whole remaining budget onto whichever
    # arm of a statistical tie happened to land highest.
    done = [t for t in study.get_trials(deepcopy=False)
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    if not done:
        sys.exit("no COMPLETE trial in this study")
    top = max(done, key=lambda t: t.value)
    t, tied = top, [top]
    if args.one_se > 0:
        n = max(1, int(top.user_attrs.get("n_runs", len(args.folds) * len(args.seeds))))
        sem = args.one_se / n ** 0.5
        tied = sorted((x for x in done if x.value >= top.value - sem), key=lambda x: -x.value)
        cost = {x.number: epoch_sec(x.number) for x in tied}
        # Only pay for the cheaper arm of a tie when it is cheaper by a margin that measurement can see. In the
        # arch block the tie set spanned 46 to 221 s/epoch and this rule saved a factor of five; in optim and head
        # every candidate costs 24-26 s/epoch, and taking "the cheapest" there would hand the decision to a 0.1 s
        # difference in a median -- giving up real score in exchange for no real compute.
        ceiling = cost[top.number] * (1 - args.cost_margin) if cost[top.number] == cost[top.number] else None
        priced = [x for x in tied if cost[x.number] == cost[x.number]
                  and (ceiling is None or cost[x.number] <= ceiling)]
        if priced:
            t = min(priced, key=lambda x: (cost[x.number], -x.value))
        print(f"one-SE rule: sd {args.one_se:.4f} over {n} runs -> sem {sem:.4f}; {len(tied)} trial(s) within "
              f"one sem of t{top.number} ({top.value:.4f}); a tie is only broken on cost by a trial at least "
              f"{args.cost_margin:.0%} cheaper than t{top.number}'s {cost[top.number]:.1f} s/epoch", file=sys.stderr)
        for x in tied:
            print(f"  t{x.number:<3d} {x.value:.4f}  -{top.value - x.value:.4f}  {cost[x.number]:7.1f} s/epoch"
                  f"{'  <- selected' if x.number == t.number else ''}", file=sys.stderr)
    resolved = dict(CURRENT[args.block], **t.params)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(resolved, indent=1))
    print(" ".join(to_args(resolved)))
    print(f"selected trial {t.number}: mean val macro AUPRC {t.value:.4f} "
          f"({t.user_attrs.get('n_runs', '?')} runs, sd {t.user_attrs.get('sd', float('nan')):.4f})"
          + (f"; argmax was t{top.number} at {top.value:.4f}" if t.number != top.number else ""), file=sys.stderr)
    sys.exit(0)

# The baseline must end up with a score. A trial left RUNNING by a killed job never completes and would block the
# baseline for ever, so only COMPLETE and WAITING count as "already there" (at worst one baseline run is repeated).
# Only the worker of queue line 0 may enqueue it, otherwise every worker that starts while the baseline is still
# RUNNING adds another copy of it (seen live: trials 3 and 4 were both duplicates of trial 0).
KEEP_STATES = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.WAITING, optuna.trial.TrialState.RUNNING)
if args.sampler_seed == 0 and not any(t.params == CURRENT[args.block] and t.state in KEEP_STATES
                                      for t in study.get_trials(deepcopy=False)):
    study.enqueue_trial(CURRENT[args.block], skip_if_exists=False)


def run_one(h, tag, fold, seed):
    """one panrm_train.py run; returns its best validation macro AUPRC"""
    out = Path(args.study) / "runs"
    # The shared cache was built with --dedup_max_mismatch 8 and --dedup_cache_from does NOT re-check that value,
    # so a trial that moves the mismatch threshold has to compute its own masks (a few minutes) or it would train on
    # the mm 8 pairs while reporting mm 6 or 12.
    mm = int(h.get("dedup_max_mismatch", FIXED.get("dedup_max_mismatch", 8)))
    cache = ["--dedup_cache_from", args.dedup.format(fold=fold)] if mm == 8 else []
    cmd = [sys.executable, "-u", "scripts/panrm_train.py", "--data", args.data, "--out", str(out),
           "--encoder", args.encoder,
           "--fold", str(fold), "--seed", str(seed), "--epochs", str(args.epochs), "--patience", str(args.patience),
           "--sampling", "temp", "--tag", tag, *cache,
           *args.base.split(), *to_args(FIXED), *to_args(h)]
    subprocess.run(cmd, check=True)
    hist = pd.read_csv(out / f"{args.encoder}_all_pair_{tag}_f{fold}_s{seed}" / "history.csv")
    return float(hist.val_macro_auprc.max()), int(hist.val_macro_auprc.idxmax()) + 1


def score(h, tag, folds, seeds):
    vals, eps = [], []
    for fold in folds:
        for seed in seeds:
            v, e = run_one(h, tag, fold, seed)
            vals.append(v)
            eps.append(e)
            print(f"  {tag} f{fold} s{seed}: {v:.4f} (epoch {e})", flush=True)
    return vals, eps


def objective(trial):
    h = space(trial)
    tag = f"{args.block}{trial.number:03d}"
    print(f"##### trial {trial.number}: {json.dumps(h)}", flush=True)
    vals, eps = score(h, tag, args.folds, args.seeds)
    trial.set_user_attr("n_runs", len(vals))
    trial.set_user_attr("sd", float(pd.Series(vals).std()) if len(vals) > 1 else 0.0)
    trial.set_user_attr("best_epochs", eps)
    return float(sum(vals) / len(vals))


if args.confirm:
    done = [t for t in study.get_trials(deepcopy=False) if t.value is not None]
    # Distinct CONFIGURATIONS, not distinct trial numbers. A block can hold the same parameters twice: the
    # baseline is enqueued once but its WAITING trial can be popped by two workers at the same time through the
    # journal storage, and the data block ended with t4 and t5 identical (0.7678 both, bit for bit, because a
    # run of this pipeline is deterministic). Confirming both would spend a 40-epoch run proving that.
    seen, uniq = set(), []
    for t in sorted(done, key=lambda t: -t.value):
        k = tuple(sorted(t.params.items()))
        if k in seen:
            print(f"  skipping t{t.number}: same parameters as a better-scoring trial already in the list")
            continue
        seen.add(k)
        uniq.append(t)
    top = uniq[:args.confirm]
    # A confirm pass is a serial loop, and at 40 epochs its runs are the most expensive in the whole search, so
    # it is shardable: `--confirm_shard 1/4` takes the 2nd, 6th, ... of the top list. Every shard sees the same
    # ordered list, so the shards partition it exactly and each writes its own confirm.csv.
    if args.confirm_shard:
        i, n = (int(x) for x in args.confirm_shard.split("/"))
        top = top[i::n]
        print(f"  shard {i}/{n}: trials {[t.number for t in top]}")
    rows = []
    for t in top:
        h = space(optuna.trial.FixedTrial(t.params)) if t.params else {}
        vals, eps = score(h, f"confirm{t.number:03d}", args.folds, args.seeds)
        s = pd.Series(vals)
        rows.append(dict(trial=t.number, screen_value=round(t.value, 4), confirm_mean=round(s.mean(), 4),
                         confirm_sd=round(s.std(), 4), n_runs=len(vals), median_epoch=int(pd.Series(eps).median()),
                         **{f"params_{k}": v for k, v in t.params.items()}))
        name = f"confirm_{args.confirm_shard.replace('/', 'of')}.csv" if args.confirm_shard else "confirm.csv"
        pd.DataFrame(rows).to_csv(OUT / name, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    sys.exit(0)

study.optimize(objective, n_trials=args.trials, catch=(subprocess.CalledProcessError,))
df = study.trials_dataframe()
df.to_csv(OUT / "trials.csv", index=False)
print(df[["number", "value", "state"] + [c for c in df.columns if c.startswith("params_")]].to_string(index=False))
