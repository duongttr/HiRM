import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import fm, fm.pretrained as P
from argparse import Namespace
p = hf_hub_download("multimolecule/rnafm", "model.safetensors"); c = hf_hub_download("multimolecule/rnafm", "config.json")
sd = load_file(p); cfg = json.load(open(c))
print({k: cfg[k] for k in cfg if k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings", "vocab_size", "position_embedding_type", "emb_layer_norm_before", "token_dropout", "pad_token_id", "mask_token_id")})
print(len(sd), "HF tensors"); [print(" ", k, tuple(v.shape)) for k, v in list(sd.items())[:22]]; [print(" ", k, tuple(v.shape)) for k, v in list(sd.items())[-8:]]
alphabet = fm.Alphabet.from_architecture("ESM-1b") if hasattr(fm, "Alphabet") else None
import fm.model as M, inspect
print("fm model classes:", [n for n in dir(M) if n[0].isupper()])
