import time, numpy as np, torch
from multimolecule import RnaTokenizer, RnaFmModel
t0 = time.time()
tok = RnaTokenizer.from_pretrained("multimolecule/rnafm")
model = RnaFmModel.from_pretrained("multimolecule/rnafm").eval().cuda().half()
print("loaded in %.0fs, params %.1fM, max_position %s" % (time.time() - t0, sum(p.numel() for p in model.parameters()) / 1e6, model.config.max_position_embeddings))
X = np.load("/path/to/HiRM/prep_h/seq_1001.npy", mmap_mode="r")
rows = np.sort(np.random.default_rng(0).choice(X.shape[0], 1024, replace=False))
seqs = ["".join("ACGUN"[b] for b in X[r]) for r in rows]
enc = tok(seqs[:2], return_tensors="pt")
print("tokens per seq", enc["input_ids"].shape, "first ids", enc["input_ids"][0, :6].tolist())
for bs in (32, 64):
    torch.cuda.synchronize(); t = time.time(); n = 0
    with torch.no_grad():
        for i in range(0, 512, bs):
            e = tok(seqs[i:i + bs], return_tensors="pt")
            h = model(input_ids=e["input_ids"].cuda(), attention_mask=e["attention_mask"].cuda()).last_hidden_state
            n += len(h)
    torch.cuda.synchronize()
    print(f"batch {bs}: {n / (time.time() - t):.0f} seq/s, hidden {tuple(h.shape)}, mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
