"""Fixed synopsis embeddings (DESIGN.md section 2). No fine-tuning, no alternative encoders.

    python -B embed.py      # reads synopsis/full/synopses.csv, writes embeddings/movie_embeddings.npz + provenance.json
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CACHE_DIR = Path(os.environ.get("SYNOPSIS_HF_CACHE",
                                "/private/tmp/claude-501/-Users-pengruichen-Desktop-STUDY-ML-project/"
                                "0f45ed90-a2fe-4c19-8914-8c5d1155373d/scratchpad/hf_cache"))
MAX_LEN = 256                 # encoder input limit incl. [CLS] and [SEP]
W = MAX_LEN - 2               # content tokens per window
O = 64                        # overlap in tokens
STRIDE = W - O
BATCH = 32
# only the files the PyTorch encoder needs (about 92 MB); other formats are never downloaded
MODEL_FILES = ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"]


def window_starts(n: int) -> list[int]:
    return list(range(0, max(n - O, 1), STRIDE))


def windows(ids: list[int]) -> list[list[int]]:
    return [ids[s:s + W] for s in window_starts(len(ids))]


def load_encoder():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    path = snapshot_download(MODEL_ID, revision=REVISION, cache_dir=str(CACHE_DIR), allow_patterns=MODEL_FILES)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, dtype=torch.float32).eval()
    return tok, model, path


def encode_windows(win_ids: list[list[int]], tok, model):
    """[CLS] + window + [SEP]; mean over mask-1 positions (incl. specials); L2 normalise."""
    import torch
    out = []
    with torch.no_grad():
        for b in range(0, len(win_ids), BATCH):
            chunk = [[tok.cls_token_id] + w + [tok.sep_token_id] for w in win_ids[b:b + BATCH]]
            L = max(map(len, chunk))
            ids = torch.tensor([c + [tok.pad_token_id] * (L - len(c)) for c in chunk])
            mask = torch.tensor([[1] * len(c) + [0] * (L - len(c)) for c in chunk])
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(pooled, p=2, dim=1))
    return torch.cat(out).numpy() if out else None


def embed_text(text: str, tok, model):
    import numpy as np
    ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
    wins = windows(ids)
    E = encode_windows(wins, tok, model)
    wts = np.array([len(w) for w in wins], dtype=np.float64)
    v = (E.astype(np.float64) * wts[:, None]).sum(0) / wts.sum()
    v = v / np.linalg.norm(v)
    return v.astype(np.float32), len(ids), len(wins)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import numpy as np
    import pandas as pd
    import torch
    import transformers
    import sentence_transformers
    torch.set_num_threads(4)
    src = HERE / "synopsis" / "full" / "synopses.csv"
    df = pd.read_csv(src)
    df = df[df["status"] == "ok"].sort_values("movieId")
    tok, model, path = load_encoder()
    vecs, ntok, nwin = [], [], []
    for t in df["synopsis"].astype(str):
        v, n, k = embed_text(t, tok, model)
        vecs.append(v); ntok.append(n); nwin.append(k)
    out = HERE / "embeddings"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "movie_embeddings.npz", movieId=df["movieId"].to_numpy(), emb=np.stack(vecs),
                        n_tokens=np.array(ntok), n_windows=np.array(nwin))
    prov = {"model_id": MODEL_ID, "revision": REVISION, "license": "apache-2.0",
            "files_sha256": {f: sha256(Path(path) / f) for f in ("model.safetensors", "tokenizer.json", "config.json",
                                                                 "1_Pooling/config.json", "modules.json")},
            "max_input_tokens": MAX_LEN, "window_content_tokens": W, "overlap_tokens": O, "stride": STRIDE,
            "window_pooling": "mean over attention-mask-1 positions incl. [CLS]/[SEP], then L2 normalise",
            "movie_pooling": "content-token-count weighted mean of window embeddings, then L2 normalise",
            "tokenizer": "model tokenizer, uncased WordPiece, add_special_tokens=False, no truncation",
            "device": "cpu", "dtype": "float32", "batch_windows": BATCH, "torch_threads": 4,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "sentence_transformers": sentence_transformers.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__, "python": sys.version.split()[0]},
            "synopses_csv_sha256": sha256(src), "n_movies_embedded": int(len(df)),
            "tokens_per_movie": {"median": float(np.median(ntok)), "max": int(max(ntok))},
            "windows_per_movie": {"median": float(np.median(nwin)), "max": int(max(nwin))},
            "embeddings_sha256": sha256(out / "movie_embeddings.npz")}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
