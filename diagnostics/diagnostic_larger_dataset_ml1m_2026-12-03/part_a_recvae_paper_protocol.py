"""Part A (PLAN.md): RecVAE with the authors' protocol and defaults on MovieLens-1M; popularity and EASE baselines.

    ~/venvs/ds4023_recvae/bin/python -B part_a_recvae_paper_protocol.py
"""

import copy
import functools
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "diagnostic_recvae_2026-12-03"))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
import torch                                                         # noqa: E402

import recvae as R                                                   # noqa: E402

HIDDEN, LATENT, GAMMA, BATCH, EPOCHS, SEED, HELDOUT = 600, 200, 0.005, 500, 50, 1337, 600
EASE_GRID = (100.0, 200.0, 500.0, 1000.0, 2000.0)
# authors' run.py settings that differ from the small-data diagnostic: batch 500 and multi-threaded CPU
R._pass = functools.partial(R._pass, batch=BATCH)
R.set_determinism = lambda: (torch.set_num_threads(8), torch.use_deterministic_algorithms(True))


def preprocess():
    raw = pd.read_csv(HERE / "data_download" / "ml-1m" / "ratings.dat", sep="::", engine="python",
                      names=["userId", "movieId", "rating", "timestamp"])
    raw = raw[raw.rating > 3.5]
    uc = raw.groupby("userId").size()
    raw = raw[raw.userId.isin(uc.index[uc >= 5])]
    unique_uid = np.sort(raw.userId.unique())
    np.random.seed(98765)
    unique_uid = unique_uid[np.random.permutation(unique_uid.size)]
    n = unique_uid.size
    tr_u, vd_u, te_u = unique_uid[:n - 2 * HELDOUT], unique_uid[n - 2 * HELDOUT:n - HELDOUT], unique_uid[n - HELDOUT:]
    train = raw[raw.userId.isin(tr_u)]
    sid = pd.unique(train.movieId)
    col = {m: j for j, m in enumerate(sid)}

    def split(plays):
        plays = plays[plays.movieId.isin(sid)]
        tr, te = [], []
        np.random.seed(98765)
        for _, g in plays.groupby("userId"):
            k = len(g)
            if k >= 5:
                idx = np.zeros(k, dtype=bool)
                idx[np.random.choice(k, size=int(0.2 * k), replace=False).astype("int64")] = True
                tr.append(g[~idx])
                te.append(g[idx])
            else:
                tr.append(g)
        return pd.concat(tr), pd.concat(te)

    def dense(df, users):
        r = {u: i for i, u in enumerate(users)}
        M = np.zeros((len(users), len(sid)), dtype=np.float32)
        M[df.userId.map(r).to_numpy(), df.movieId.map(col).to_numpy()] = 1
        return M

    out = {"train": dense(train, tr_u)}
    for name, users in (("val", vd_u), ("test", te_u)):
        a, b = split(raw[raw.userId.isin(users)])
        us = np.sort(a.userId.unique())
        out[name + "_in"], out[name + "_out"] = dense(a, us), dense(b, us)
    meta = {"likes_after_filter": int(len(raw)), "users": int(n), "train_users": int(len(tr_u)), "items": int(len(sid)),
            "val_users": int(out["val_in"].shape[0]), "test_users": int(out["test_in"].shape[0])}
    return out, meta


def metrics(pred, X_in, X_out):
    pred = pred.astype(np.float64).copy()
    pred[X_in > 0] = -np.inf
    keep = X_out.sum(1) > 0
    pred, X_out = pred[keep], X_out[keep]
    res = {}
    order = np.argsort(-pred, axis=1, kind="stable")
    disc = 1.0 / np.log2(np.arange(2, 102))
    top = np.take_along_axis(X_out, order[:, :100], axis=1)
    n = X_out.sum(1)
    idcg = np.array([disc[:int(min(k, 100))].sum() for k in n])
    res["ndcg@100"] = float(((top * disc).sum(1) / idcg).mean())
    for k in (20, 50):
        res[f"recall@{k}"] = float((top[:, :k].sum(1) / np.minimum(k, n)).mean())
    res["users"] = int(keep.sum())
    return res


def main():
    t0 = time.time()
    D, meta = preprocess()
    print(json.dumps(meta))
    hist, best = [], {"ndcg": -1.0}

    def at(epoch, model):
        v = metrics(R.log_pi_np(model, D["val_in"]), D["val_in"], D["val_out"])["ndcg@100"]
        hist.append({"epoch": epoch, "val_ndcg@100": v})
        if v > best["ndcg"]:
            best.update(ndcg=v, epoch=epoch, state=copy.deepcopy(model.state_dict()))
        print(f"epoch {epoch} val ndcg@100 {v:.4f} best {best['ndcg']:.4f}", flush=True)

    model, log = R.train(D["train"], {"hidden": HIDDEN, "latent": LATENT, "gamma": GAMMA}, SEED, EPOCHS,
                         checkpoints=range(1, EPOCHS + 1), on_checkpoint=at)
    model.load_state_dict(best["state"])
    rv = {s: metrics(R.log_pi_np(model, D[f"{s}_in"]), D[f"{s}_in"], D[f"{s}_out"]) for s in ("val", "test")}
    pop_scores = D["train"].sum(0)
    pop = {s: metrics(np.tile(pop_scores, (len(D[f"{s}_in"]), 1)), D[f"{s}_in"], D[f"{s}_out"]) for s in ("val", "test")}
    X = D["train"].astype(np.float64)
    G0 = X.T @ X
    ease_val, Bs = {}, {}
    for lam in EASE_GRID:
        P = np.linalg.inv(G0 + lam * np.eye(len(G0)))
        B = -P / np.diag(P)
        np.fill_diagonal(B, 0.0)
        Bs[lam] = B
        ease_val[lam] = metrics(D["val_in"] @ B, D["val_in"], D["val_out"])["ndcg@100"]
    lam = max(EASE_GRID, key=lambda l: (ease_val[l], -l))
    ease = {s: metrics(D[f"{s}_in"] @ Bs[lam], D[f"{s}_in"], D[f"{s}_out"]) for s in ("val", "test")}
    out = {"data": meta, "settings": {"hidden": HIDDEN, "latent": LATENT, "gamma": GAMMA, "batch": BATCH, "epochs": EPOCHS,
                                      "seed": SEED, "lr": R.LR, "dropout": R.DROPOUT, "n_enc": R.N_ENC, "n_dec": R.N_DEC},
           "recvae": rv, "recvae_best_epoch": best["epoch"], "recvae_n_trainable": log["n_trainable"],
           "recvae_train_seconds": log["train_seconds"], "popularity": pop, "ease": ease, "ease_lambda": lam,
           "ease_val_grid": {str(k): v for k, v in ease_val.items()}, "val_curve": hist,
           "loss_curve": {k: log[k] for k in ("enc_mll", "enc_kld", "dec_mll")}, "wall_seconds": time.time() - t0}
    (HERE / "outputs" / "part_a_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n{'model':<12}{'split':<6}{'NDCG@100':>10}{'Recall@20':>11}{'Recall@50':>11}")
    for name, r in (("RecVAE", rv), (f"EASE λ={lam:g}", ease), ("Popularity", pop)):
        for s in ("val", "test"):
            print(f"{name:<12}{s:<6}{r[s]['ndcg@100']:>10.4f}{r[s]['recall@20']:>11.4f}{r[s]['recall@50']:>11.4f}")
    print(f"RecVAE best epoch {best['epoch']}, params {log['n_trainable']:,}, train {log['train_seconds']:.0f}s")


if __name__ == "__main__":
    main()
