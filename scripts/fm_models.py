"""Frozen DNA / RNA foundation models as HiRM encoders: one adapter per model, same interface as rnafm.py.

Each adapter maps our uint8 windows (B, 1001; A C G T N = 0..4) to the model's tokens, returns one feature vector per
window (the hidden state at the centre nucleotide + the mean over the window, as for RNA-FM), and runs a masked- or
next-token check on real windows, so a wrongly loaded checkpoint shows up as chance accuracy before any training.

  splicebert  yangheng/SpliceBERT-1024nt (MIT): BERT 6 x 512 on pre-mRNA of 72 vertebrates, one token per nucleotide
  hyenadna    LongSafari/hyenadna-small-32k-seqlen-hf (BSD-3): Hyena 4 x 256 on the human genome, causal; the centre
              state of the forward strand and of the reverse complement (so both flanks are seen) + forward mean
  dnabert2    zhihan1996/DNABERT-2-117M: BERT 12 x 768 on 135 genomes, BPE; centre = the token covering nucleotide 500,
              mean over the non-special tokens; the Triton flash-attention path is switched off
  ntv3        InstaDeepAI/NTv3_100M_pre (gated, non-commercial licence): U-Net conv tower + transformer + deconv tower,
              one token per nucleotide, 24 species; loaded from a local bundle (<repo>/models/ntv3_100m_pre:
              weights + its modeling code, downloaded with the user's accepted licence); needs transformers >= 4.55.
              The length must be a multiple of 128 and there is no attention mask, so windows are padded with N to 1024

    python fm_models.py splicebert hyenadna dnabert2     # check + throughput
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent     # the repo, found from this file: a Slurm job runs on the host,
                                                 # where the container's /path/to/HiRM does not exist

CENTRE = 500
COMPLEMENT = torch.tensor([3, 2, 1, 0, 4])          # A<->T, C<->G, N


def _mask_positions(tok, allowed, rate=0.15, seed=0):
    g = torch.Generator(device=tok.device).manual_seed(seed)
    ok = torch.zeros_like(tok, dtype=torch.bool)
    for a in allowed:
        ok |= tok == a
    return (torch.rand(tok.shape, device=tok.device, generator=g) < rate) & ok


class SpliceBert:
    name, repo, dim = "splicebert", "yangheng/SpliceBERT-1024nt", 1024
    MAP = torch.tensor([6, 7, 8, 9, 5])              # A C G T N -> vocab ids ([CLS]=2, [SEP]=3, [MASK]=4)

    def load(self):
        from transformers import BertForMaskedLM
        self.m = BertForMaskedLM.from_pretrained(self.repo).eval().cuda().half()
        return self

    def tokens(self, x):
        t = self.MAP.to(x.device)[x.long().clamp(max=4)]
        b = len(t)
        return torch.cat([torch.full((b, 1), 2, device=x.device), t, torch.full((b, 1), 3, device=x.device)], 1)

    @torch.no_grad()
    def features(self, x):
        h = self.m.bert(input_ids=self.tokens(x)).last_hidden_state[:, 1:-1].float()
        return torch.cat([h[:, CENTRE], h.mean(1)], 1)

    @torch.no_grad()
    def check(self, x):
        tok = self.tokens(x)
        masked = _mask_positions(tok, (6, 7, 8, 9))
        logits = self.m(input_ids=tok.masked_fill(masked, 4)).logits[..., 6:10]
        return float(((logits.argmax(-1) + 6)[masked] == tok[masked]).float().mean())


class HyenaDna:
    name, repo, dim = "hyenadna", "LongSafari/hyenadna-small-32k-seqlen-hf", 768
    MAP = torch.tensor([7, 8, 9, 10, 11])            # A C G T N -> vocab ids, [SEP]=1 appended

    def load(self):
        from transformers import AutoModelForCausalLM
        self.m = AutoModelForCausalLM.from_pretrained(self.repo, trust_remote_code=True).eval().cuda()
        return self

    def tokens(self, x):
        t = self.MAP.to(x.device)[x.long().clamp(max=4)]
        return torch.cat([t, torch.ones((len(t), 1), dtype=t.dtype, device=x.device)], 1)

    @torch.no_grad()
    def features(self, x):
        fwd = self.m.hyena(self.tokens(x)).last_hidden_state[:, :-1].float()
        rc = COMPLEMENT.to(x.device)[x.long().clamp(max=4)].flip(1)
        rev = self.m.hyena(self.tokens(rc)).last_hidden_state[:, :-1].float()
        return torch.cat([fwd[:, CENTRE], rev[:, x.shape[1] - 1 - CENTRE], fwd.mean(1)], 1)

    @torch.no_grad()
    def check(self, x):
        tok = self.tokens(x)
        logits = self.m(tok).logits[:, :-2, 7:11]      # predict nucleotide t+1 from state t
        target = tok[:, 1:-1]
        keep = (target >= 7) & (target <= 10)
        return float(((logits.argmax(-1) + 7) == target)[keep].float().mean())


class DnaBert2:
    name, repo, dim = "dnabert2", "zhihan1996/DNABERT-2-117M", 1536

    def load(self):
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        from transformers.models.bert.configuration_bert import BertConfig
        self.tok = AutoTokenizer.from_pretrained(self.repo, trust_remote_code=True)
        # DNABERT-2's README: pass transformers' own BertConfig, its remote config class no longer matches
        self.m = AutoModelForMaskedLM.from_pretrained(self.repo, trust_remote_code=True, config=BertConfig.from_pretrained(self.repo))
        for name, mod in list(sys.modules.items()):  # its Triton kernel breaks on current Triton: use plain attention
            if name.endswith("bert_layers") and hasattr(mod, "flash_attn_qkvpacked_func"):
                mod.flash_attn_qkvpacked_func = None
        self.m = self.m.eval().cuda()
        return self

    def encode(self, x):
        seqs = ["".join("ACGTN"[b] for b in row) for row in x.cpu().numpy()]
        enc = self.tok(seqs, return_tensors="pt", padding=True, return_offsets_mapping=True)
        off = enc.pop("offset_mapping")
        centre = ((off[..., 0] <= CENTRE) & (off[..., 1] > CENTRE)).float().argmax(1)
        content = (off[..., 1] > off[..., 0]) & enc["attention_mask"].bool()
        return {k: v.cuda() for k, v in enc.items() if k in ("input_ids", "attention_mask")}, centre.cuda(), content.cuda()

    @torch.no_grad()
    def features(self, x):
        enc, centre, content = self.encode(x)
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.m.bert(**enc)
        h = (out[0] if isinstance(out, tuple) else out.last_hidden_state).float()
        mean = (h * content[..., None]).sum(1) / content.sum(1, keepdim=True).clamp(min=1)
        return torch.cat([h[torch.arange(len(h)), centre], mean], 1)

    @torch.no_grad()
    def check(self, x):
        enc, _, content = self.encode(x)
        ids = enc["input_ids"]
        g = torch.Generator(device=ids.device).manual_seed(0)
        masked = (torch.rand(ids.shape, device=ids.device, generator=g) < 0.15) & content
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.m(input_ids=ids.masked_fill(masked, self.tok.mask_token_id), attention_mask=enc["attention_mask"]).logits
        return float((logits.argmax(-1)[masked] == ids[masked]).float().mean())


class NTv3:
    name, repo, dim = "ntv3", str(ROOT / "models/ntv3_100m_pre"), 1536
    MAP = torch.tensor([6, 8, 9, 7, 10])             # A C G T N -> vocab (A=6 T=7 C=8 G=9 N=10, <mask>=2)
    PAD_LEFT, PAD_RIGHT = 11, 12                     # 1001 -> 1024 with N

    def load(self):
        from transformers import AutoModelForMaskedLM
        # the bundle's modeling file imports its config relatively, with an absolute import as a fallback, and
        # transformers 4.46 reads that fallback line out of the except branch and calls the sibling a missing
        # package; the bundle on the path makes that check pass, while the relative import is still the one that runs
        sys.path.insert(0, self.repo)
        try:
            self.m = AutoModelForMaskedLM.from_pretrained(self.repo, trust_remote_code=True).eval().cuda()
        finally:
            sys.path.remove(self.repo)
        return self

    def tokens(self, x):
        t = self.MAP.to(x.device)[x.long().clamp(max=4)]
        b = len(t)
        return torch.cat([torch.full((b, self.PAD_LEFT), 10, device=x.device), t, torch.full((b, self.PAD_RIGHT), 10, device=x.device)], 1)

    @torch.no_grad()
    def features(self, x):
        out = self.m(input_ids=self.tokens(x), output_hidden_states=True)
        h = out.hidden_states[-1][:, self.PAD_LEFT:self.PAD_LEFT + x.shape[1]].float()
        return torch.cat([h[:, CENTRE], h.mean(1)], 1)

    @torch.no_grad()
    def check(self, x):
        tok = self.tokens(x)
        masked = _mask_positions(tok, (6, 7, 8, 9))
        logits = self.m(input_ids=tok.masked_fill(masked, 2)).logits[..., 6:10]
        return float(((logits.argmax(-1) + 6)[masked] == tok[masked]).float().mean())


ADAPTERS = {a.name: a for a in (SpliceBert, HyenaDna, DnaBert2, NTv3)}
CHANCE = dict(splicebert=0.30, hyenadna=0.30, dnabert2=0.02, ntv3=0.30)     # accuracy a correctly loaded model must beat


def get(name):
    return ADAPTERS[name]().load()


if __name__ == "__main__":
    import json
    import time
    X = np.load(ROOT / "prep_h/seq_1001.npy", mmap_mode="r")
    x = torch.from_numpy(np.asarray(X[np.sort(np.random.default_rng(0).choice(X.shape[0], 128, replace=False))])).cuda()
    import os
    path = ROOT / "prep_h/fm_check.json"
    report = json.load(open(path)) if os.path.exists(path) else {}             # models may be checked in separate runs
    for name in sys.argv[1:]:
        try:
            a = get(name)
            acc = a.check(x[:64])
            torch.cuda.synchronize(); t = time.time()
            for i in range(0, 128, 32):
                f = a.features(x[i:i + 32])
            torch.cuda.synchronize()
            report[name] = dict(check_accuracy=round(acc, 3), chance_bar=CHANCE[name], passed=acc > CHANCE[name],
                                seq_per_s=round(128 / (time.time() - t)), feat_dim=int(f.shape[1]))
        except Exception as e:
            report[name] = dict(passed=False, error=repr(e)[:500])
        print(name, json.dumps(report[name]), flush=True)
        a = None
        torch.cuda.empty_cache()
    json.dump(report, open(path, "w"), indent=1)
