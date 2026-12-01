"""Development test only: a small fake all-A table in GLORI-tools' m6A_caller format (18 tab-separated columns)
from the published both-replicate sites plus nearby genomic A's, to exercise q14_sites.build / q14_eval end to end
before the real run exists. Never used for any reported number.  usage: python -I devtest_fake_alla.py OUT_DIR"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import q14_sites as Q  # noqa: E402

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
both = pd.read_parquet(Q.W / "glori_both_reps.parquet").sample(3000, random_state=0)
fa = Q.Fasta(Q.REF / "hg38_ucsc.fa")
rng = np.random.default_rng(0)
lines = []
for r in both.itertuples():
    lines.append([r.Chr, r.Sites, r.Strand, r.Gene, "x", r.Transcript, "x", "x", "0.02", "60,50,20,0,0,30", 60, max(int(r.AGcov), 20),
                  20, 0.4, "1e-10", 1.0, 50.0, "a|b"])
    want = "A" if r.Strand == "+" else "T"
    for off in rng.integers(-1500, 1500, 40):
        p = int(r.Sites + off)
        if fa.fetch(r.Chr, p - 1, p) != want:
            continue
        ratio = 0.3 if rng.random() < 0.05 else 0.0
        lines.append([r.Chr, p, r.Strand, r.Gene if rng.random() > 0.05 else "ELSE", "x", r.Transcript, "x", "x", "0.02",
                      "30,30,0,0,0,30", 30, 30, int(ratio * 30), ratio, "0.9", 1.0, 50.0, "a|b"])
pd.DataFrame(lines).to_csv(out / "rep1.totalm6A.txt", sep="\t", header=False, index=False)
print(len(lines), "rows")
