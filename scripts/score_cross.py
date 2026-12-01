"""Run panrm_train.py --score_cross on a finished run, its flags rebuilt from that run's own config.json.

The cross-modification specificity test of supplementary S3d: every sampled test positive is scored through the
head of every pair of another modification. The flags come from config.json rather than being retyped, so the
model that is loaded is built exactly as it was trained.

usage: python scripts/score_cross.py RUN_DIR [N]        e.g. runs_h/P/baselines/splicebert_all_pair_f2_s0 200
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "/CBBL/home/duongtt/rm_project/venvs/panrm/bin/python"
SKIP = {"name", "base", "holdout", "datasets", "ism", "ism_datasets", "bench_speed", "annot_features", "embed_n",
        "dump_embed", "score_seqs", "score_feats", "score_levels", "score_heads", "score_cross", "annot_perm",
        "no_dedup"}


def argv(run):
    c = json.load(open(ROOT / run / "config.json"))
    src = (ROOT / "scripts/panrm_train.py").read_text()
    opts = set(re.findall(r'add_argument\("--([a-z0-9_]+)"', src)) | set(re.findall(r'\("([a-z0-9_]+)", (?:int|float)\)', src))
    out = []
    for k, v in c.items():
        if k in SKIP or k not in opts or v is None or v is False or v == "" or v == []:
            continue
        if v is True:
            out.append(f"--{k}")
        else:
            out += [f"--{k}", ",".join(map(str, v)) if isinstance(v, list) else str(v)]
    return out


if __name__ == "__main__":
    run, n = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "200")
    cmd = [PY, "scripts/panrm_train.py", *argv(run), "--no_dedup", "--score_cross", n]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd, cwd=ROOT))
