"""Score RNA sequences with a released HiRM model. Standalone: torch, numpy, pandas and a .pt file.

  python hirm_predict.py --weights HiRM-S_seed0.pt  --input sites.csv --out scored.csv
  python hirm_predict.py --weights HiRM-ST_seed0.pt --input sites.csv --features feats.npy --out scored.csv
  python hirm_predict.py --weights HiRM-S_seed0.pt  --list-pairs

`--input` is a CSV or parquet with two columns:
  seq   the sequence centred on the candidate base: odd length, at most 1001 nt, A/C/G/U (T is accepted, any
        other character is read as N, and a shorter sequence is padded with N on both sides)
  pair  which species-modification pair to score it as, e.g. hg38__m6A. `--list-pairs` prints all 88 names.
The output is the input with a `probability` column added.

HiRM-ST also needs the 41 transcript-context features per row, as a float array saved with numpy.save in the
same row order (`--features`). For sequence alone, use the HiRM-S weights.

The model reads the central `window` nucleotides (201 in the released configuration); longer sequences are
cropped to that centre, exactly as in training.

The class definitions below are copied verbatim from scripts/panrm_train.py by scripts/make_release_predictor.py;
do not edit them here. Generated for the weights shipped with this paper and checked against the saved test
probabilities (see hirm_predict_verification.csv).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Module-level values the lifted classes read. load() fills them from the checkpoint before building the model.
# ANN_MU, ANN_SD and ANN_COLS only SIZE buffers at construction: HiRM-ST registers ann_mu, ann_sd, ann_block,
# ann_present and ann_none as buffers, so their real values arrive with the state dict a moment later. The names
# and order of the 41 transcript-context features are in annotation_columns.json beside this script.
DS_MOD = DS_SP = None
MODS, SPECIES = [], []
ANN_MU = ANN_SD = None
ANN_COLS = {"block": [], "present_cols": [], "none_col": 0}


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


# ---- loading and scoring --------------------------------------------------------------------------------------
def load(weights, device="cpu"):
    """returns (model, config, pair names)"""
    global DS_MOD, DS_SP, MODS, SPECIES, ANN_MU, ANN_SD
    blob = torch.load(weights, map_location=device, weights_only=False)
    cfg, pairs = blob["config"], list(blob["datasets"])
    SPECIES, MODS = list(blob["species"]), list(blob["mods"])
    dev = torch.device(device)
    DS_MOD = torch.tensor([MODS.index(p.split("__", 1)[1]) for p in pairs], device=dev)
    DS_SP = torch.tensor([SPECIES.index(p.split("__", 1)[0]) for p in pairs], device=dev)
    sd = blob["state_dict"]
    n_ann = sd["ann_mu"].numel() if "ann_mu" in sd else 0
    ANN_MU, ANN_SD = np.zeros(n_ann, np.float32), np.ones(n_ann, np.float32)
    globals()["ANN_COLS"] = {"block": [], "present_cols": [], "none_col": 0}
    model = HiRM2(cfg, len(pairs)).to(dev)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"these weights do not match this architecture: missing {list(missing)[:4]}, "
                         f"unexpected {list(unexpected)[:4]}")
    model.eval()
    return model, cfg, pairs


def encode(seqs, length=1001):
    """A/C/G/U(T) -> 0..3, anything else -> 4, centred in `length` positions, as training stores them"""
    code = np.full(256, 4, np.int8)
    for i, ch in enumerate("ACGU"):
        code[ord(ch)] = code[ord(ch.lower())] = i
    code[ord("T")] = code[ord("t")] = 3
    out = np.full((len(seqs), length), 4, np.int8)
    for i, s in enumerate(map(str, seqs)):
        if len(s) % 2 == 0 or len(s) > length:
            raise SystemExit(f"row {i}: length {len(s)}; the sequence must be odd and at most {length} nt")
        o = (length - len(s)) // 2
        out[i, o:o + len(s)] = code[np.frombuffer(s.encode(), np.uint8)]
    return torch.from_numpy(out)


def predict(model, pairs, seqs, pair_names, feats=None, batch=256, device="cpu"):
    idx = {p: i for i, p in enumerate(pair_names)}
    unknown = sorted(set(pairs) - set(idx))
    if unknown:
        raise SystemExit(f"unknown pair(s): {unknown[:5]}. --list-pairs shows the {len(pair_names)} names.")
    X = encode(seqs)
    j = torch.tensor([idx[p] for p in pairs], dtype=torch.long)
    A = None if feats is None else torch.from_numpy(np.asarray(feats, np.float32))
    dev = torch.device(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            kw = {"a": A[i:i + batch].to(dev)} if A is not None else {}
            out.append(torch.sigmoid(model(X[i:i + batch].to(dev).long(),
                                           j[i:i + batch].to(dev), **kw)).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def main():
    ap = argparse.ArgumentParser(description="Score RNA sequences with a released HiRM model.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input")
    ap.add_argument("--features", help="HiRM-ST only: .npy of the 41 transcript-context features per row")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--list-pairs", action="store_true")
    a = ap.parse_args()
    model, cfg, pair_names = load(a.weights, a.device)
    if a.list_pairs:
        print("\n".join(pair_names))
        return
    if not (a.input and a.out):
        raise SystemExit("give --input and --out (or --list-pairs)")
    src = Path(a.input)
    q = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
    for c in ("seq", "pair"):
        if c not in q.columns:
            raise SystemExit(f"{src} has no column {c!r}; it has {list(q.columns)}")
    feats = np.load(a.features) if a.features else None
    if feats is not None and len(feats) != len(q):
        raise SystemExit(f"--features has {len(feats)} rows, the input has {len(q)}")
    if getattr(model, "ann_dim", 0) and feats is None:
        raise SystemExit("these weights are HiRM-ST and need --features; use the HiRM-S weights for sequence only")
    q["probability"] = predict(model, q.pair.astype(str), q.seq, pair_names, feats, a.batch, a.device)
    if Path(a.out).suffix == ".parquet":
        q.to_parquet(a.out, index=False)
    else:
        q.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(q)} rows, window {cfg.get('window')} nt, "
          f"probability {q.probability.min():.4f}..{q.probability.max():.4f}")


if __name__ == "__main__":
    main()
