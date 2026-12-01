"""Inference throughput (1,001-nt windows scored per second) of HiRM at every width and of the foundation-model encoders,
for the speed-vs-accuracy figure. Same conditions for all: one GPU, bf16 autocast, real windows from prep_h already on
the GPU, timing from uint8 windows to the encoder output (tokenisation included; the HiRM/HiRM head on top of a
foundation model costs < 0.1 % and is left out). Largest throughput over batch sizes 64-1024; OOM sizes skipped.

    python bench_speed.py MODEL [MODEL ...]    # hirm_n hirm_s hirm_m hirm_l hirm_x hirm_xl rnafm evormd splicebert hyenadna dnabert2 ntv3
Appends one JSON line per model to runs_h/speed/speed.jsonl. Run dnabert2 / hyenadna / splicebert with PYTHONPATH=/path/to/pylib/tf4,
ntv3 with /path/to/pylib/tf457 (as run_E10_fm.sh).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
OUT = Path("/path/to/HiRM/runs_h/speed/speed.jsonl")
SIZES = dict(n=(8, 16, 32, 32), s=(16, 32, 64, 64), m=(16, 64, 128, 128), l=(32, 96, 192, 192), x=(32, 128, 256, 256),
             xl=(32, 192, 384, 384))                                      # token, conv, lstm hidden, embed (run_E22_sizes.sh)


def build(name):
    """-> (forward(x_u8) callable, parameter count)"""
    if name.startswith("hirm_"):
        from hirm_model import HiRM
        t, c, h, e = SIZES[name[5:]]
        cfg = dict(token_dim=t, conv_channels=c, conv_kernels=(3, 7, 11), lstm_hidden=h, lstm_layers=2, embed_dim=e, dropout=0.3)
        ds = [f"sp{i % 27}__mod{i % 16}" for i in range(88)]
        m = HiRM(cfg, ds, sorted({d.split("__")[0] for d in ds}), sorted({d.split("__")[1] for d in ds})).eval().cuda()
        idx = torch.zeros(1024, dtype=torch.long, device="cuda")
        return (lambda x: m(x.long(), idx[:len(x)])), m
    if name in ("rnafm", "evormd"):
        import rnafm
        m = rnafm.load("cuda")
        if name == "rnafm":
            return (lambda x: m(rnafm.tokenize(x))), m
        return (lambda x: m(rnafm.tokenize(x[:, 480:521]))), m             # EvoRMD reads the central 41 nt
    import fm_models
    a = fm_models.ADAPTERS[name]().load()
    a.m = a.m.float()
    return a.features, a.m


def throughput(fwd, X):
    best = {}
    for bs in (64, 128, 256, 512, 1024):
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(2):                                         # warm-up
                    fwd(X[i * bs % len(X):][:bs])
                torch.cuda.synchronize()
                n, t = 0, time.time()
                while n < 4096 or time.time() - t < 5:
                    i = n % (len(X) - bs)
                    fwd(X[i:i + bs])
                    n += bs
                torch.cuda.synchronize()
            best[bs] = n / (time.time() - t)
        except torch.OutOfMemoryError:
            break
        finally:
            torch.cuda.empty_cache()
    return best


if __name__ == "__main__":
    Xn = np.load("/path/to/HiRM/prep_h/seq_1001.npy", mmap_mode="r")
    X = torch.from_numpy(np.asarray(Xn[np.sort(np.random.default_rng(0).choice(Xn.shape[0], 8192, replace=False))])).cuda()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        try:
            fwd, m = build(name)
            best = throughput(fwd, X)
            bs = max(best, key=best.get)
            rec = dict(model=name, params_m=round(sum(p.numel() for p in m.parameters()) / 1e6, 3), windows_per_s=round(best[bs]),
                       batch=bs, by_batch={k: round(v) for k, v in best.items()}, gpu=torch.cuda.get_device_name())
        except Exception as e:
            rec = dict(model=name, error=repr(e)[:400])
        print(json.dumps(rec), flush=True)
        with open(OUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        fwd = m = None
        torch.cuda.empty_cache()
