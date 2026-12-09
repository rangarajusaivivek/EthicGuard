"""Step 2 (Colab GPU): per-user-day email keyword text -> 768-d sentence embeddings.

    python -m ethicguard.embed --work work --encoder roberta-base          # real run
    python -m ethicguard.embed --work work --encoder hashing               # tests only

The encoder is frozen (mean-pooled last hidden state, L2-normalised). See README
for why the encoder is not fine-tuned on labels.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from . import config as C


def hashing_encoder():
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(n_features=C.EMBED_DIM, alternate_sign=True, norm="l2")
    return lambda texts: hv.transform(texts).toarray().astype(np.float32)


def hf_encoder(name, max_len, batch):
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(dev).eval()
    if dev == "cuda":
        model = model.half()

    @torch.no_grad()
    def enc(texts):
        out = []
        for i in range(0, len(texts), batch):
            b = tok(list(texts[i:i + batch]), padding=True, truncation=True, max_length=max_len,
                    return_tensors="pt").to(dev)
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(v.float(), dim=1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, C.EMBED_DIM), np.float32)
    return enc, dev


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--encoder", default="roberta-base")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args(argv)
    out_dir = os.path.join(a.work, "embeddings")
    os.makedirs(out_dir, exist_ok=True)
    if a.encoder == "hashing":
        enc, dev = hashing_encoder(), "cpu"
    else:
        enc, dev = hf_encoder(a.encoder, a.max_len, a.batch)
    t0 = time.time()
    parts = sorted(glob.glob(os.path.join(a.work, "email_text", "part-*.parquet")))
    for p in parts:
        dst = os.path.join(out_dir, os.path.basename(p))
        if os.path.exists(dst):
            continue  # resumable (Colab sessions end)
        df = pd.read_parquet(p)
        df = df[df["text"].str.strip() != ""]
        v = enc(df["text"].tolist())
        o = df[["user", "day", "sentiment"]].copy()
        o["emb"] = list(v.astype(np.float16))
        o.to_parquet(dst, index=False)
        print(f"[{time.time()-t0:6.0f}s] {os.path.basename(p)}: {len(df)} user-days", flush=True)
    with open(os.path.join(a.work, "embed_meta.json"), "w") as f:
        json.dump({"encoder": a.encoder, "max_len": a.max_len, "device": dev, "parts": len(parts),
                   "pooling": "mean, L2-normalised", "fine_tuned": False}, f, indent=2)


if __name__ == "__main__":
    main()
