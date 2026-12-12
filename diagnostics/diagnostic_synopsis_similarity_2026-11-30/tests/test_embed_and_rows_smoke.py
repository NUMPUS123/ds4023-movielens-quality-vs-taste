"""Smoke tests on the audit-sample synopses (no evaluation, no validation scoring).
Run: python -B tests/test_embed_and_rows_smoke.py"""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import embed as EM
import synfeat as S
import experiments as X

syn = pd.read_csv(EM.HERE / "synopsis" / "audit_sample" / "synopses.csv")
syn = syn[syn.status == "ok"]
tok, model, path = EM.load_encoder()
from sentence_transformers import SentenceTransformer
st = SentenceTransformer(path, device="cpu")
# 1) single-window pooling == SentenceTransformer.encode
for t in ["A toy cowboy is jealous of a new space ranger toy.", syn.synopsis.iloc[0][:600], syn.synopsis.iloc[1][:900]]:
    ids = tok(t, add_special_tokens=False)["input_ids"]
    assert len(ids) <= EM.W, len(ids)
    a = EM.encode_windows([ids], tok, model)[0]; b = st.encode([t])[0]
    print(f"tokens {len(ids):3d}  cos(mine, ST) = {a @ b / np.linalg.norm(a) / np.linalg.norm(b):.8f}")
# 2) long synopses: windows, determinism, unit norm
t0 = time.time()
out = [EM.embed_text(t, tok, model) for t in syn.synopsis.iloc[:25]]
print(f"25 synopses in {time.time() - t0:.1f}s; tokens median {np.median([o[1] for o in out]):.0f}, "
      f"windows {sorted(set(o[2] for o in out))}")
again = EM.embed_text(syn.synopsis.iloc[3], tok, model)
assert np.array_equal(again[0], out[3][0]) and all(abs(np.linalg.norm(o[0]) - 1) < 1e-5 for o in out)
print("deterministic re-embedding and unit norm: ok")
# 3) row building with these sample embeddings (no scoring)
emb = S.Embeddings(syn.movieId.iloc[:25].to_numpy(), np.stack([o[0] for o in out]))
movies, ratings, splits = X.load_all()
rows, log, info = S.training_rows(movies, splits[0], emb)
c = S.train(rows)
print(f"rows {len(rows)}, users {len(info)}, sim nonzero {int((rows.sim != 0).sum())}, coef shapes "
      f"{[v.shape for v in c.values()]}, finite {all(np.all(np.isfinite(v)) for v in c.values())}")
