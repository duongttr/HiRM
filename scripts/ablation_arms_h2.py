"""The ablation arms of the hirm2 final model, derived from the final model's own command line.

usage: python scripts/ablation_arms_h2.py [--base-file <txt>] [--out runs_h/P/ablation/arms.json] [--queue ...]

Each arm switches off ONE component of the configuration that was actually selected, so an arm can never test
something the model does not have. The base is read from the file the final run's flags were generated into,
not retyped, and the script refuses to run if that base is not the head the project decided on.

Groups, and what each is for. The list was cut from 22 arms to 13 by the user on 2026-11-05; what went, and
why, is recorded here rather than in a commit message, because "we did not test that" is a question a reviewer
asks and a deleted arm leaves no trace:

  head        the paper's claim is a four-level additive head (global + modification + species + dataset).
              ONE arm: `head_glob_only` removes the three conditional levels together. The per-level arms
              (`head_no_mod`, `head_no_sp`, `head_no_ds`, `head_no_glob`) were dropped at the user's
              instruction -- the levels substitute for one another, so dropping them one at a time can report
              "no level matters" while dropping all three collapses the model, which is the failure mode the
              prototype 2x2 already showed at small scale.
  trunk       depth, kernel set, readout, and the Mamba2 comparison the architecture choice rests on.
  window      201 nt was chosen by HPO over 501 and the full 1001. These two are the expensive arms (an S4D
              layer is O(L log L), so 1001 costs roughly 5x per epoch) and the only ones that say whether the
              cheap window gave anything away.
  sampling    `sampling_cap` switches the RULE for building an epoch (temperature -> cap). The final model
              runs under `--sampling temp`, which hpo.py hard-codes for every trial, so the search never
              compared the two rules at all. Its three parameters (--alpha, --max_repeat,
              --max_pairs_per_dataset) are NOT given arms: the data block already scored 18 points on exactly
              those three axes under this protocol, and an ablation of them would re-measure that surface at
              one point. Cite runs_h/HPO3/staged/data/trials.csv instead.
  loss        pairwise against plain BCE.
  leakage     what the dedup controls are worth. These are NOT performance knobs: every one should RAISE the
              test score, and the amount is the size of the leakage the control removes. `no_dedup_cross`
              speaks to the open question in README q17 -- dedup runs per modification, so homology ACROSS
              modifications is never removed.
  regime      share_none, already running beside the final model.

Two more arms were dropped, both measured rather than guessed:

  head_proto    the prototype in place of the linear per-dataset level. It was removed from the model on
                2026-11-04 on a dedicated held-out 2x2 (figs/README q18: -0.0058 / -0.0215 held-out,
                -0.0094 / -0.0223 trained, 2 of 7 pairs won), which is a stronger test than one ablation run
                would be. The numbers are in runs_h/P/proto_test/.
  head_wd_flat  the three head levels losing their own weight decay. The head block searched exactly those
                three decays and its whole spread, 0.0127, came in BELOW this pipeline's one-run sd of 0.0131
                -- it could not separate them. Worth knowing when writing the methods: the chosen decays
                (mod 0.0131, species 0.0026, dataset 0.0039) are all SMALLER than the trunk's 0.0353, so the
                head levels are less regularised than the trunk and the "shrinkage towards the parent level"
                story is not something this configuration demonstrates.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--base-file", default=None, help="file holding the final model's flags on one line")
p.add_argument("--out", default="runs_h/P/ablation/arms.json")
p.add_argument("--queue", default="queue/ablation_h2.txt")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--patience", type=int, default=10)
a = p.parse_args()

BASE = Path(a.base_file).read_text().strip()
for must in ("--encoder hirm2", "--head_wd_sp", "--readout centre,mean", "--window 201",
             "--sampling temp"):          # the search ran under temp; a cap base would make 9 of 13 arms lies
    assert must in BASE, f"base does not look like the decided final model: missing {must!r}"
assert "--proto " not in BASE and "--no_head" not in BASE, "base must be the full four-level head"


def drop(flag, nargs=1):
    t = BASE.split()
    i = t.index(flag)
    return " ".join(t[:i] + t[i + 1 + nargs:])


ARMS = {
    # head: the three conditional levels together, not one at a time (see the module docstring)
    "head_glob_only": f"{BASE} --no_head_mod --no_head_sp --no_head_ds",
    # trunk
    "ssm_1layer":     drop("--ssm_layers") + " --ssm_layers 1",
    "conv_single":    drop("--conv_kernels") + " --conv_kernels 7",
    "ro_centre_only": drop("--readout") + " --readout centre",
    "ro_mean_only":   drop("--readout") + " --readout mean",
    "ssm_mamba2":     f"{BASE} --ssm_impl mamba2",
    # window
    "window_501":     drop("--window") + " --window 501",
    "window_1001":    drop("--window"),                      # no --window means the full 1001 nt
    # the epoch-building rule, which the search never varied
    "sampling_cap":   drop("--sampling") + " --sampling cap",
    # loss
    "loss_bce":       f"{BASE} --loss bce",
    # leakage controls: each should RAISE the score, and by how much is the point
    "no_ctx_match":   f"{BASE} --no_context_match",
    "no_dedup_self":  f"{BASE} --no_dedup_self",
    "no_dedup_cross": f"{BASE} --no_dedup_cross",
    "no_dedup":       f"{BASE} --no_dedup",
}

(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
(ROOT / a.out).write_text(json.dumps(ARMS, indent=1) + "\n")

PY = "$PY -u scripts/panrm_train.py --data prep_h --out runs_h/P/ablation"
DEDUP = "--dedup_cache_from runs_h/E1/dedup_cnnbilstm_all_pair_f2_88ds.pt"
lines = [f"# {len(ARMS)} ablation arms of the hirm2 final model, generated by scripts/ablation_arms_h2.py.",
         "# Each is one run: fold 2, seed 0, the same split and the same dedup cache as the reference, which is",
         "# the final model itself (runs_h/P/ablation/cv/_reference). An arm that changes the dedup rule builds",
         "# its own mask instead of reusing the cache, since the cache IS the thing it is switching off.", "#"]
for name, args_ in ARMS.items():
    cache = "" if name.startswith("no_dedup") else f" {DEDUP}"
    lines.append(f"{PY} --tag {name} {args_} --fold 2 --seed 0 --epochs {a.epochs} --patience {a.patience} "
                 f"--share all{cache} && $PY -u scripts/cv.py --folds runs_h/P/ablation/hirm2_all_pair_{name}_f2_s0 "
                 f"--out runs_h/P/ablation/cv/{name}")
(ROOT / a.queue).write_text("\n".join(lines) + "\n")
print(f"{len(ARMS)} arms -> {a.out}, {a.queue}")
for k in ARMS:
    print(f"  {k}")
