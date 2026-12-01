"""HiRM as a standalone module, split into the parts the paper describes. Same computation and weights as
SharedCNNBiLSTM(hier_head=True) in panrm_train.py; HiRM.load() maps that class's state_dict onto these modules.

    x (B, 1001) tokens A C G U N = 0 1 2 3 4, dataset index ds (B,)
    1. SequenceEncoder   token embedding -> 3 parallel convs (k 3/7/11) -> 2-layer BiLSTM  -> per-position states (B, L, 2H)
    2. Readout           attention pool + centre state + max pool -> Linear + GELU          -> z_seq (B, D)
    3. Conditioning      + dataset, species and modification embeddings                     -> z (B, D)
    4. Trunk             LayerNorm -> Linear -> GELU -> Dropout                              -> h (B, D)
    5. HierarchicalHead  w = w_mod(m) + w_ds(d), b likewise; logit = <h, w> + b               -> (B,)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SequenceEncoder(nn.Module):
    def __init__(self, token_dim=16, conv_channels=64, conv_kernels=(3, 7, 11), lstm_hidden=128, lstm_layers=2, dropout=0.3):
        super().__init__()
        self.tok = nn.Embedding(5, token_dim, padding_idx=4)
        self.convs = nn.ModuleList([nn.Conv1d(token_dim, conv_channels, k, padding=k // 2) for k in conv_kernels])
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(conv_channels * len(conv_kernels), lstm_hidden, num_layers=lstm_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if lstm_layers > 1 else 0.0)

    def forward(self, x):
        h = self.tok(x).transpose(1, 2)                                   # (B, token_dim, L)
        h = torch.cat([F.relu(conv(h)) for conv in self.convs], dim=1)    # (B, 3C, L), length kept (stride 1, padding k//2)
        out, _ = self.lstm(self.drop(h).transpose(1, 2))                  # (B, L, 2H)
        return out


class Readout(nn.Module):
    """Pooling(s) of the BiLSTM states, concatenated and projected. parts names the pooling(s):
    attn (unconditional attention), attnmod (attention whose query is the modification + species embedding),
    centre (the state at the candidate site), max."""

    def __init__(self, lstm_hidden=128, embed_dim=128, dropout=0.3, parts=("attn", "centre", "max")):
        super().__init__()
        self.parts = list(parts)
        h2 = 2 * lstm_hidden
        if "attn" in self.parts:
            self.attn = nn.Linear(h2, 1)
        if "attnmod" in self.parts:
            self.attn_q, self.attn_k = nn.Linear(embed_dim, h2), nn.Linear(h2, h2)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Sequential(nn.Linear(len(self.parts) * h2, embed_dim), nn.GELU())

    def forward(self, out, cond=None):
        pooled, w = [], None
        for r in self.parts:
            if r == "attn":
                w = torch.softmax(self.attn(out).squeeze(-1), dim=1)      # (B, L) attention weights
                pooled.append((out * w.unsqueeze(-1)).sum(1))
            elif r == "attnmod":
                q = self.attn_q(cond)                                     # (B, 2H) query from the conditioning vector
                w = torch.softmax((self.attn_k(out) * q.unsqueeze(1)).sum(-1) / math.sqrt(out.shape[-1]), dim=1)
                pooled.append((out * w.unsqueeze(-1)).sum(1))
            elif r == "centre":
                pooled.append(out[:, (out.shape[1] - 1) // 2])            # state at the candidate site (index 500)
            elif r == "max":
                pooled.append(out.max(1).values)
        return self.proj(self.drop(torch.cat(pooled, dim=1))), w


class Conditioning(nn.Module):
    def __init__(self, n_datasets, n_species, n_mods, embed_dim=128):
        super().__init__()
        self.cond_ds = nn.Embedding(n_datasets, embed_dim)
        self.cond_sp = nn.Embedding(n_species, embed_dim)
        self.cond_mod = nn.Embedding(n_mods, embed_dim)

    def forward(self, z, ds, sp, mod, parts=("ds", "sp", "mod")):
        for p, e, i in (("ds", self.cond_ds, ds), ("sp", self.cond_sp, sp), ("mod", self.cond_mod, mod)):
            if p in parts:
                z = z + e(i)
        return z


class Trunk(nn.Module):
    def __init__(self, embed_dim=128, dropout=0.3):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, z):
        return self.mlp(z)


class HierarchicalHead(nn.Module):
    """One linear head per modification plus a per-dataset residual (zero at init), so a small dataset starts from,
    and stays close to, its modification's head. With glob, a third level shared by every dataset is added."""

    def __init__(self, n_datasets, n_mods, embed_dim=128, glob=False):
        super().__init__()
        self.mod_w, self.mod_b = nn.Embedding(n_mods, embed_dim), nn.Embedding(n_mods, 1)
        self.head_w, self.head_b = nn.Embedding(n_datasets, embed_dim), nn.Embedding(n_datasets, 1)
        self.glob = glob
        if glob:
            self.glob_w, self.glob_b = nn.Parameter(torch.zeros(embed_dim)), nn.Parameter(torch.zeros(1))

    def forward(self, h, ds, mod):
        w = self.mod_w(mod) + self.head_w(ds)
        b = self.mod_b(mod) + self.head_b(ds)
        if self.glob:
            w, b = w + self.glob_w, b + self.glob_b
        return (h * w).sum(-1) + b.squeeze(-1)


class HiRM(nn.Module):
    PARTS = {"tok": "encoder", "convs": "encoder", "lstm": "encoder", "attn": "readout", "proj": "readout",
             "attn_q": "readout", "attn_k": "readout",
             "cond_ds": "cond", "cond_sp": "cond", "cond_mod": "cond", "mlp": "trunk",
             "head_w": "head", "head_b": "head", "mod_w": "head", "mod_b": "head",
             "glob_w": "head", "glob_b": "head"}

    def __init__(self, cfg, datasets, species, mods):
        super().__init__()
        self.datasets, self.species, self.mods = list(datasets), list(species), list(mods)
        d = cfg["embed_dim"]
        self.encoder = SequenceEncoder(cfg["token_dim"], cfg["conv_channels"], tuple(cfg["conv_kernels"]),
                                       cfg["lstm_hidden"], cfg["lstm_layers"], cfg["dropout"])
        parts = [r for r in str(cfg.get("readout") or "attn,centre,max").split(",") if r]
        self.readout = Readout(cfg["lstm_hidden"], d, cfg["dropout"], parts)
        self.cond_parts = [] if cfg.get("cond", "ds,sp,mod") == "none" else str(cfg.get("cond") or "ds,sp,mod").split(",")
        self.cond = Conditioning(len(datasets), len(species), len(mods), d)
        self.trunk = Trunk(d, cfg["dropout"])
        self.head = HierarchicalHead(len(datasets), len(mods), d, cfg.get("head_global", False))
        self.register_buffer("ds_sp", torch.tensor([self.species.index(x.split("__")[0]) for x in datasets]))
        self.register_buffer("ds_mod", torch.tensor([self.mods.index(x.split("__")[1]) for x in datasets]))

    def forward(self, x, ds):
        sp, mod = self.ds_sp[ds], self.ds_mod[ds]
        states = self.encoder(x)
        q = self.cond.cond_mod(mod) + self.cond.cond_sp(sp)        # query of the attnmod pooling
        z, _ = self.readout(states, q)
        h = self.trunk(self.cond(z, ds, sp, mod, self.cond_parts))
        return self.head(h, ds, mod)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(ck["config"], ck["datasets"], ck["species"], ck["mods"])
        sd = {f"{cls.PARTS[k.split('.')[0]]}.{k}": v for k, v in ck["state_dict"].items()}
        model.load_state_dict(sd, strict=False)
        missing = set(model.state_dict()) - set(sd) - {"ds_sp", "ds_mod"}
        assert not missing, missing
        return model.eval(), ck
