"""RNA-FM (Chen et al. 2022) re-built in plain PyTorch and loaded from the multimolecule/rnafm checkpoint on Hugging Face.

The official download (proj.cse.cuhk.edu.hk) answers 403 and the multimolecule package does not import with current
transformers, so the ESM-1b-style encoder is written out here from multimolecule's modeling_rnafm.py: 12 pre-LN layers,
640-d, 20 heads, GELU FFN 5120, learned absolute positions (token i uses row i + 2), LayerNorm after the embeddings and
after the last layer, <cls> ... <eos> around the sequence. Weights: multimolecule/rnafm, AGPL-3.0.

    python rnafm.py        # masked-token check on real windows + throughput
"""
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = {"<pad>": 0, "<cls>": 1, "<eos>": 2, "<mask>": 4, "A": 6, "C": 7, "G": 8, "U": 9, "N": 10}
BASE_TO_TOKEN = torch.tensor([6, 7, 8, 9, 10])      # our uint8 codes A C G T N -> RNA-FM tokens


class Layer(nn.Module):
    def __init__(self, d, heads, ff, eps):
        super().__init__()
        self.heads = heads
        self.ln_attn = nn.LayerNorm(d, eps=eps)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ln_ff = nn.LayerNorm(d, eps=eps)
        self.ff1, self.ff2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x, pad_mask):
        b, n, d = x.shape
        h = self.ln_attn(x)
        q, k, v = (f(h).view(b, n, self.heads, d // self.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=pad_mask)
        x = x + self.o(a.transpose(1, 2).reshape(b, n, d))
        return x + self.ff2(F.gelu(self.ff1(self.ln_ff(x))))


class RnaFm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, eps = cfg["hidden_size"], cfg["layer_norm_eps"]
        self.tok = nn.Embedding(cfg["vocab_size"], d, padding_idx=0)
        self.pos = nn.Embedding(cfg["max_position_embeddings"], d)
        self.ln_emb = nn.LayerNorm(d, eps=eps)
        self.layers = nn.ModuleList([Layer(d, cfg["num_attention_heads"], cfg["intermediate_size"], eps) for _ in range(cfg["num_hidden_layers"])])
        self.ln_out = nn.LayerNorm(d, eps=eps)
        self.lm_dense, self.lm_ln = nn.Linear(d, d), nn.LayerNorm(d, eps=eps)
        self.lm_bias = nn.Parameter(torch.zeros(cfg["vocab_size"]))

    def forward(self, tokens):
        """tokens (B, n) incl. <cls>/<eos>, no padding -> hidden states (B, n, 640)."""
        n = tokens.shape[1]
        x = self.ln_emb(self.tok(tokens) + self.pos(torch.arange(n, device=tokens.device) + 2))
        for layer in self.layers:
            x = layer(x, None)
        return self.ln_out(x)

    def mlm_logits(self, h):
        return self.lm_ln(F.gelu(self.lm_dense(h))) @ self.tok.weight.T + self.lm_bias


def load(device="cuda"):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    cfg = json.load(open(hf_hub_download("multimolecule/rnafm", "config.json")))
    sd = load_file(hf_hub_download("multimolecule/rnafm", "model.safetensors"))
    m = RnaFm(cfg)
    new = {"tok.weight": sd["model.embeddings.word_embeddings.weight"], "pos.weight": sd["model.embeddings.position_embeddings.weight"],
           "ln_emb.weight": sd["model.embeddings.layer_norm.weight"], "ln_emb.bias": sd["model.embeddings.layer_norm.bias"],
           "ln_out.weight": sd["model.encoder.layer_norm.weight"], "ln_out.bias": sd["model.encoder.layer_norm.bias"],
           "lm_dense.weight": sd["lm_head.transform.dense.weight"], "lm_dense.bias": sd["lm_head.transform.dense.bias"],
           "lm_ln.weight": sd["lm_head.transform.layer_norm.weight"], "lm_ln.bias": sd["lm_head.transform.layer_norm.bias"],
           "lm_bias": sd["lm_head.bias"]}
    names = dict(ln_attn="attention.layer_norm", q="attention.self.query", k="attention.self.key", v="attention.self.value",
                 o="attention.output.dense", ln_ff="layer_norm", ff1="intermediate.dense", ff2="output.dense")
    for i in range(cfg["num_hidden_layers"]):
        for ours, theirs in names.items():
            for p in ("weight", "bias"):
                new[f"layers.{i}.{ours}.{p}"] = sd[f"model.encoder.layer.{i}.{theirs}.{p}"]
    m.load_state_dict(new, strict=True)
    return m.eval().to(device)


def tokenize(x_u8):
    """(B, L) uint8 A C G T N codes -> (B, L + 2) RNA-FM tokens."""
    t = BASE_TO_TOKEN.to(x_u8.device)[x_u8.long().clamp(max=4)]
    b = len(t)
    return torch.cat([torch.full((b, 1), VOCAB["<cls>"], device=t.device), t, torch.full((b, 1), VOCAB["<eos>"], device=t.device)], 1)


if __name__ == "__main__":
    import time
    import numpy as np
    m = load().half()
    print(f"RNA-FM loaded: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters")
    X = np.load("/path/to/HiRM/prep_h/seq_1001.npy", mmap_mode="r")
    rows = np.sort(np.random.default_rng(0).choice(X.shape[0], 256, replace=False))
    x = torch.from_numpy(np.asarray(X[rows])).cuda()
    tok = tokenize(x)
    g = torch.Generator(device="cuda").manual_seed(0)
    masked = (torch.rand(tok.shape, device="cuda", generator=g) < 0.15) & (tok >= 6) & (tok <= 9)
    with torch.no_grad():
        logits = m.mlm_logits(m(tok.masked_fill(masked, VOCAB["<mask>"])))
    pred = logits[..., 6:10].argmax(-1) + 6
    print(f"masked-token accuracy {(pred[masked] == tok[masked]).float().mean():.3f} (chance about 0.25-0.30)")
    for bs in (32, 64, 128):
        xs = torch.from_numpy(np.asarray(X[np.sort(np.random.default_rng(1).choice(X.shape[0], 1024, replace=False))])).cuda()
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            for i in range(0, 1024, bs):
                h = m(tokenize(xs[i:i + bs]))
        torch.cuda.synchronize()
        print(f"batch {bs}: {1024 / (time.time() - t):.0f} seq/s, hidden {tuple(h.shape)}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
