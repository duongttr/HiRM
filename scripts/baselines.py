"""E3 baselines on SubRNAMod, one model per dataset, on exactly the training pairs PanRM used (notebook 02's baselines).

  ctx_lr   logistic regression on the one-hot +-2 nt around the centre (measures the assay-context artifact)
  kmer_lr  logistic regression on 1/2/3-mer frequencies of the whole 1001 nt window + one-hot +-10 nt
  cnn      02's DeepM6ASeq-style two-layer CNN, BCE on rows, ReduceLROnPlateau, early stopping on validation AUPRC
  multirm   MultiRM (Song et al. 2021) as notebook 03: frozen 3-mer Word2Vec 300-d, BiLSTM 256, Bahdanau attention, 51 nt,
            Adam 1e-3, ExponentialLR 0.8, batch 64, 10 epochs, best epoch by validation AUPRC
  transrnam TransRNAm (Wang et al. 2023) as notebook 04, at its native 601 nt (v3 had to use 501): same Word2Vec,
            6-head self-attention, mean pool, Linear 512 + CNN, Adam 1e-4, ExponentialLR 0.95, batch 64, 10 epochs

Training rows = the positives and negatives of the context-matched pairs of panrm_train.py, after the same dedup (the
keep masks are read from PanRM's dedup cache of this fold). Validation (capped) and test rows are identical too, and the
predictions carry the homolog_other flag, so summarize.py treats these runs like PanRM runs.

usage: python baselines.py --data prep --out runs/E3 --fold 0 --dedup_cache runs/E1/dedup_cnnbilstm_all_pair_f0_88ds.pt \
         --homolog runs/E1/homolog_f0.parquet [--models ctx_lr,kmer_lr,cnn]
"""
import argparse
import itertools
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--fold", type=int, required=True, help="validation fold 0..4; -1 = train on all five folds")
p.add_argument("--fold0_dir", default="", help="with --fold -1: dir holding <model>_f0/results.csv, source of each dataset's epochs and threshold")
p.add_argument("--oof_dir", default="", help="with --fold -1: dir holding <model>/{oof_thresholds,best_epochs}.csv written by cv.py over this\n"
                                             "model's per-fold runs. Preferred over --fold0_dir: it gives the baselines the SAME\n"
                                             "pooled out-of-fold epoch and threshold estimate that PanRM's 80 % runs get, instead of\n"
                                             "a single fold-0 validation split, so the comparison table is symmetric.")
p.add_argument("--dedup_cache", required=True)
p.add_argument("--homolog", default="", help="per-row conserved flags (block split only; the homology split carries them in meta)")
p.add_argument("--models", default="ctx_lr,kmer_lr,cnn")
p.add_argument("--w2v", default="", help="embeddings_12RM.pkl (MultiRM's 3-mer Word2Vec) for multirm / transrnam")
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--patience", type=int, default=5)
p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--val_cap", type=int, default=20000)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {msg}", flush=True)


# ---- data: same helpers as panrm_train.py ------------------------------------------------------------------------
DATA = Path(args.data)
X = np.load(DATA / "seq_1001.npy", mmap_mode="r")
L = X.shape[1]
C = (L - 1) // 2
import pyarrow.parquet as pq
HAS_CONSERVED = "conserved" in pq.read_schema(DATA / "meta.parquet").names
meta = pd.read_parquet(DATA / "meta.parquet", columns=["row", "ds", "label", "part", "pairID", "ctx"] + (["conserved"] if HAS_CONSERVED else []))
meta["ds"] = meta.ds.astype(str)
DATASETS = meta[meta.label == 1].groupby("ds").size().sort_values(kind="stable").index.tolist()
BY_DS = {d: g for d, g in meta.groupby("ds", sort=False)}
CACHE = torch.load(args.dedup_cache, weights_only=False)
HOM = pd.read_parquet(args.homolog).set_index("row").homolog_other if args.homolog else None
CTX_W = np.array([1, 2, 1, 2, 1])
DIGITS = np.array([625, 125, 25, 5, 1])


def ctx_score(neg_ctx, pos_ctx):
    return ((((neg_ctx[:, None] // DIGITS) % 5) == ((pos_ctx[:, None] // DIGITS) % 5)) * CTX_W).sum(1)


def fetch(rows):
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    out = np.empty((len(rows), L), dtype=np.uint8)
    out[order] = X[rows[order]]
    return out


def balance_1to1(g, context=True):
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
    return pos, pd.concat([first, rest]).head(len(pos))


def make_pairs(g):
    pos, neg = balance_1to1(g)
    matched = neg[neg.pairID.isin(pos.row)].drop_duplicates("pairID")
    rest_pos = pos[~pos.row.isin(matched.pairID)].row.values
    rest_neg = neg[~neg.row.isin(matched.row)].row.values
    n = min(len(rest_pos), len(rest_neg))
    return np.concatenate([matched.pairID.values, rest_pos[:n]]), np.concatenate([matched.row.values, rest_neg[:n]])


def cap_rows(g, cap, seed=0):
    if len(g) <= cap:
        return g
    frac = cap / len(g)
    return pd.concat([x.sample(max(1, round(len(x) * frac)), random_state=seed) for _, x in g.groupby("label")])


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


def split(d):
    g = BY_DS[d]
    tr = g[(g.part != -1) & (g.part != args.fold)]
    pr, nr = make_pairs(tr)
    k = CACHE["keep"].get(d)
    if k is not None:
        if len(k) != len(pr):
            raise SystemExit(f"{d}: dedup mask has {len(k)} rows but {len(pr)} pairs were rebuilt")
        k = k.numpy()
        pr, nr = pr[k], nr[k]
    va = g.iloc[:0] if args.fold == -1 else cap_rows(g[g.part == args.fold], args.val_cap)
    return pr, nr, va.reset_index(drop=True), g[g.part == -1].reset_index(drop=True)


# ---- models --------------------------------------------------------------------------------------------------------
def features(Xu8, kind, chunk=20_000):
    out = []
    for i in range(0, len(Xu8), chunk):
        x = Xu8[i:i + chunk].astype(np.int64)
        n = len(x)
        flank = 2 if kind == "ctx_lr" else 10
        win = np.minimum(x[:, C - flank:C + flank + 1], 4)
        oh = np.zeros((n, win.shape[1], 5), dtype=np.float32)
        np.put_along_axis(oh, win[..., None], 1.0, axis=2)
        blocks = [oh[..., :4].reshape(n, -1)]
        if kind == "kmer_lr":
            valid = x < 4
            for k in (1, 2, 3):
                m = L - k + 1
                code = np.zeros((n, m), dtype=np.int64)
                ok = np.ones((n, m), dtype=bool)
                for j in range(k):
                    code = code * 4 + np.minimum(x[:, j:j + m], 3)
                    ok &= valid[:, j:j + m]
                idx = (np.arange(n)[:, None] * 4 ** k + code)[ok]
                cnt = np.bincount(idx, minlength=n * 4 ** k).reshape(n, 4 ** k).astype(np.float32)
                blocks.append(cnt / m)
        out.append(np.concatenate(blocks, axis=1))
    return np.concatenate(out)


class CNNBaseline(nn.Module):
    def __init__(self, embed_dim=16, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(5, embed_dim, padding_idx=4)
        self.net = nn.Sequential(nn.Conv1d(embed_dim, 256, 10, padding=5), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Conv1d(256, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        h = self.net(self.embed(x).transpose(1, 2))
        return self.head(torch.cat([h.max(2).values, h.mean(2)], dim=1)).squeeze(-1)


def predict(model, Xu8, bs=2048):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        for i in range(0, len(Xu8), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(Xu8[i:i + bs]).to(DEVICE).long())).float().cpu())
    return torch.cat(out).numpy()


def fit_cnn(Xtr, ytr, Xva, yva, fixed=0):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    model = CNNBaseline().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    Xg, yg = torch.from_numpy(Xtr).to(DEVICE), torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
    best, bad, best_ep = (-1.0, None), 0, 0
    for ep in range(1, (fixed or args.epochs) + 1):
        model.train()
        perm = torch.randperm(len(Xg), device=DEVICE)
        for i in range(0, len(Xg), args.batch_size):
            idx = perm[i:i + args.batch_size]
            if len(idx) < 2:
                continue
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = nn.functional.binary_cross_entropy_with_logits(model(Xg[idx].long()).float(), yg[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        if fixed:                                 # no validation: follow fold 0's LR schedule length, keep the last epoch
            best, best_ep = (0.0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}), ep
            continue
        auprc = average_precision_score(yva, predict(model, Xva)) if 0 < yva.sum() < len(yva) else 0.0
        sched.step(auprc)
        if auprc > best[0]:
            best, bad, best_ep = (auprc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}), 0, ep
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best[1])
    return model, best_ep


# ---- published predictors (notebooks 03 and 04) -------------------------------------------------------------------
PUBLISHED = dict(
    multirm=dict(length=51, lr=1e-3, lr_decay=0.8, epochs=10, batch=64, predict_batch=2048),
    transrnam=dict(length=601, lr=1e-4, lr_decay=0.95, epochs=10, batch=64, predict_batch=512),
)


def load_w2v():
    if not args.w2v:
        return None
    d = pickle.load(open(args.w2v, "rb"))
    return np.stack([d["".join(k)] for k in itertools.product("ACGT", repeat=3)]).astype(np.float32)


W2V = load_w2v()


def kmer3(Xu8, length):
    """Centre `length` nt of the 1001 nt windows as overlapping 3-mer codes 0..63 (N read as T, as few rows carry one)."""
    h = (length - 1) // 2
    b = np.minimum(Xu8[:, C - h:C + h + 1], 3).astype(np.uint8)
    return (b[:, :-2] * 16 + b[:, 1:-1] * 4 + b[:, 2:]).astype(np.uint8)


def w2v_embedding():
    if W2V is None:
        log("Word2Vec table missing, using a trainable embedding")
        return nn.Embedding(64, 300)
    return nn.Embedding.from_pretrained(torch.from_numpy(W2V), freeze=True)


class MultiRM(nn.Module):
    def __init__(self, lstm_hidden=256, attn_hidden=100, dropout=0.5):
        super().__init__()
        self.embed = w2v_embedding()
        self.lstm = nn.LSTM(300, lstm_hidden, batch_first=True, bidirectional=True)
        self.W1 = nn.Linear(2 * lstm_hidden, attn_hidden)
        self.W2 = nn.Linear(2 * lstm_hidden, attn_hidden)
        self.V = nn.Linear(attn_hidden, 1)
        self.fc = nn.Sequential(nn.Linear(2 * lstm_hidden, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        out, (hn, _) = self.lstm(self.embed(x))
        query = torch.cat([hn[0], hn[1]], dim=1).unsqueeze(1)          # per-sample concat of both final states
        w = torch.softmax(self.V(torch.tanh(self.W1(out) + self.W2(query))), dim=1)
        return self.fc((out * w).sum(1)).squeeze(-1)


class TransRNAm(nn.Module):
    def __init__(self, heads=6, attn_dropout=0.1, pos_dropout=0.2, proj_dim=512, dropout=0.5, max_len=1000):
        super().__init__()
        d = 300
        self.embed = w2v_embedding()
        pe = torch.zeros(max_len, d)
        position = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.pos_drop = nn.Dropout(pos_dropout)
        self.attn = nn.MultiheadAttention(d, heads, dropout=attn_dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, proj_dim)
        nn.init.uniform_(self.proj.weight, -0.1, 0.1)
        nn.init.zeros_(self.proj.bias)
        n = (proj_dim - 7) // 2 + 1
        n = (n - 2) // 2 + 1
        n = (n - 2) // 2 + 1
        self.cnn = nn.Sequential(nn.Conv1d(1, 8, 7, stride=2), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Conv1d(8, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),
                                 nn.Conv1d(32, 128, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Flatten(), nn.Linear(128 * n, 256), nn.ReLU(), nn.Dropout(dropout))
        self.fc = nn.Sequential(nn.Linear(proj_dim + 256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        e = self.pos_drop(self.embed(x) + self.pe[:, :x.shape[1]])
        a, _ = self.attn(e, e, e, need_weights=False)
        h = self.norm(self.norm(a + e))
        z = self.proj(h.mean(1))
        return self.fc(torch.cat([z, self.cnn(z.unsqueeze(1))], dim=1)).squeeze(-1)


def fit_published(name, Xtr, ytr, Xva, yva, fixed=0):
    """03/04's training loop: Adam, ExponentialLR per epoch, BCE, no clipping, best epoch by validation AUPRC."""
    cfg = PUBLISHED[name]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    model = (MultiRM() if name == "multirm" else TransRNAm()).to(DEVICE)
    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=cfg["lr_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    Xg, yg = torch.from_numpy(Xtr).to(DEVICE), torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
    best, best_ep = (-1.0, None), 0
    for ep in range(1, (fixed or cfg["epochs"]) + 1):
        model.train()
        perm = torch.randperm(len(Xg), device=DEVICE)
        for i in range(0, len(Xg), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = nn.functional.binary_cross_entropy_with_logits(model(Xg[idx].long()).float(), yg[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if fixed:
            best, best_ep = (0.0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}), ep
            continue
        auprc = average_precision_score(yva, predict(model, Xva, cfg["predict_batch"])) if 0 < yva.sum() < len(yva) else 0.0
        if auprc > best[0]:
            best, best_ep = (auprc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}), ep
    model.load_state_dict(best[1])
    return model, best_ep


# ---- run -----------------------------------------------------------------------------------------------------------
for name in args.models.split(","):
    out = Path(args.out) / f"{name}_f{'full' if args.fold == -1 else args.fold}_s{args.seed}"
    ref = None
    if args.fold == -1 and args.oof_dir:       # the symmetric source: cv.py's pooled OOF over this model's fold runs
        o = Path(args.oof_dir) / name
        thr = pd.read_csv(o / "oof_thresholds.csv").set_index("dataset")
        ep = pd.read_csv(o / "best_epochs.csv").set_index("dataset")
        ref = pd.DataFrame(dict(threshold=thr.threshold, best_epoch=ep["median"]))
    elif args.fold == -1:
        ref = pd.read_csv(Path(args.fold0_dir) / f"{name}_f0" / "results.csv").set_index("dataset")
    if ref is not None:                        # a dataset with no fold model (no pairs there) takes the median epoch, threshold 0.5
        ref["best_epoch"] = ref.best_epoch.fillna(ref.best_epoch.median()).clip(lower=1).astype(int)
        ref["threshold"] = ref.threshold.fillna(0.5)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.csv").exists():
        log(f"{name}: done, skipping")
        continue
    part = out / "results_partial.csv"
    rows = pd.read_csv(part).to_dict("records") if part.exists() else []
    done = {r["dataset"] for r in rows}
    for d in DATASETS:
        if d in done:
            continue
        t = time.time()
        pr, nr, va, te = split(d)
        if len(pr) < 2:
            log(f"{name:8s} {d:28s} no training pairs left after dedup, skipped")
            rows.append(dict(dataset=d, assembly=d.split("__")[0], modification=d.split("__")[1], model=name, base=name, fold=args.fold,
                             train_pairs=0, test_pos=int(te.label.sum()), test_n=len(te)))
            pd.DataFrame(rows).to_csv(part, index=False)
            continue
        Xtr = fetch(np.concatenate([pr, nr]))
        ytr = np.concatenate([np.ones(len(pr)), np.zeros(len(nr))]).astype(int)
        Xva, yva, Xte, yte = fetch(va.row.values), va.label.values.astype(int), fetch(te.row.values), te.label.values.astype(int)
        if name in PUBLISHED:
            k = PUBLISHED[name]["length"]
            Xtr, Xva, Xte = kmer3(Xtr, k), kmer3(Xva, k), kmer3(Xte, k)
            model, ep = fit_published(name, Xtr, ytr, Xva, yva, fixed=int(ref.best_epoch.get(d, ref.best_epoch.median())) if ref is not None else 0)
            pb = PUBLISHED[name]["predict_batch"]
            pva, pte = (predict(model, Xva, pb) if len(Xva) else np.zeros(0)), predict(model, Xte, pb)
        elif name == "cnn":
            model, ep = fit_cnn(Xtr, ytr, Xva, yva, fixed=int(ref.best_epoch.get(d, ref.best_epoch.median())) if ref is not None else 0)
            pva, pte = (predict(model, Xva) if len(Xva) else np.zeros(0)), predict(model, Xte)
        else:
            clf = LogisticRegression(max_iter=3000, C=1.0).fit(features(Xtr, name), ytr)
            pva = clf.predict_proba(features(Xva, name))[:, 1] if len(Xva) else np.zeros(0)
            pte, ep = clf.predict_proba(features(Xte, name))[:, 1], 0
        thr = float(ref.threshold.get(d, 0.5)) if ref is not None else best_threshold(yva, pva)
        hom = te.conserved.values.astype(bool) if HAS_CONSERVED else te.row.map(HOM).fillna(False).astype(bool).values
        pd.DataFrame(dict(row=te.row.values, label=yte, prob=pte.astype(np.float32), homolog_other=hom)).to_parquet(out / f"pred_{d}.parquet", index=False)
        if len(yva):                           # this fold's held-out part: cv.py pools it over folds and seeds (same schema as panrm_train.py)
            pd.DataFrame(dict(row=va.row.values, label=yva.astype(np.int8),
                              prob=pva.astype(np.float32))).to_parquet(out / f"valpred_{d}.parquet", index=False)
        pos, neg = balance_1to1(te.assign(prob=pte))
        sub = pd.concat([pos, neg])
        r = dict(dataset=d, assembly=d.split("__")[0], modification=d.split("__")[1], length=PUBLISHED.get(name, {}).get("length", L), model=name, base=name, fold=args.fold,
                 seed=args.seed, head_from=d, train_pairs=len(pr), train_pairs_dropped=CACHE["dropped"].get(d, 0),
                 train_pairs_dropped_self=CACHE["self_dropped"].get(d, 0), test_leak_pct=CACHE["leak"].get(d, np.nan),
                 test_leak_neg_pct=CACHE["leak_neg"].get(d, np.nan), best_epoch=ep, threshold=round(thr, 3))
        parts = ([("val", metrics(yva, pva, thr))] if len(yva) else []) + [("test", metrics(yte, pte, thr)), ("testctx", metrics(sub.label.values.astype(int), sub.prob.values, thr))]
        for prefix, m in parts:
            r.update({f"{prefix}_{k}": (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()})
        rows.append(r)
        pd.DataFrame(rows).to_csv(part, index=False)
        log(f"{name:8s} {d:28s} train={len(ytr):>9,}  test AUROC {r['test_auroc']:.4f}  AUPRC {r['test_auprc']:.4f}  ctx {r['testctx_auroc']:.4f}  {time.time() - t:.0f}s")
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    part.unlink(missing_ok=True)
    log(f"{name}: {len(rows)} datasets done")
