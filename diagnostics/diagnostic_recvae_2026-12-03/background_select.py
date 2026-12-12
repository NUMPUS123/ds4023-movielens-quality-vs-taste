"""Background-only phase (DESIGN.md section 7): fold models -> out-of-fold B20 scores -> calibration -> epoch and
configuration selection. No validation or test user is read or scored.

    python -B background_select.py      # -> outputs/background_*.{npz,csv,json}, logs/background_training_log.json
"""

import hashlib
import json
import multiprocessing as mp
import sys
import time

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

import recvae as R                                                   # noqa: E402
import experiments as X                                              # noqa: E402
from background_training import (TrainingConfig, background_folds, build_supervision,  # noqa: E402
                                 oof_feature_sets, support_query)
from evaluate import roc_auc                                         # noqa: E402

OUT, LOGS = R.HERE / "outputs", R.HERE / "logs"
WORKERS = 12


def design_sha():
    dh = json.loads((R.HERE / "design_hash.json").read_text())["sha256"]
    assert hashlib.sha256((R.HERE / "DESIGN.md").read_bytes()).hexdigest() == dh, "DESIGN.md changed after hashing"
    return dh


def prepare(movies, split, tcfg=TrainingConfig()):
    """B20 rows and, per background fold, the training matrix of the other folds and the fold users' Support inputs."""
    base, blog = build_supervision(movies, split, R.BUDGET, tcfg, oof=oof_feature_sets(movies, split, tcfg))
    rows = base[["userId", "fold", "movieId", "label", "q"]].reset_index(drop=True)
    folds = background_folds(split, tcfg)
    bg, pos = split.background_ratings, split.config.pos_threshold
    fold_data = {}
    for f in sorted(set(folds.values())):
        fold_users = {u for u, k in folds.items() if k == f}
        M = R.LikeMatrix(bg[~bg.userId.isin(fold_users)], pos)
        assert not set(M.users.tolist()) & fold_users and set(M.users.tolist()) <= set(split.background_users)
        sub = rows[rows.fold == f]
        users = list(dict.fromkeys(sub.userId.tolist()))
        inputs, uidx = [], np.empty(len(sub), dtype=np.int64)
        for i, uid in enumerate(users):
            sup, qry = support_query(bg[bg.userId == uid], int(uid), R.BUDGET, split.config, tcfg)
            m = (sub.userId == uid).to_numpy()
            assert np.array_equal(sub.movieId.to_numpy()[m], qry) and not set(sup) & set(qry)
            inputs.append(M.vector(sup))
            uidx[m] = i
        fold_data[f] = {"matrix": M, "row_index": sub.index.to_numpy(), "users": users,
                        "inputs": np.stack(inputs), "row_uidx": uidx, "row_col": M.columns(sub.movieId)}
    return rows, blog, fold_data


def calibrate(rows, s, supported):
    return {"recvae": R.fit_logistic(s[supported], rows.label.to_numpy()[supported]),
            "fallback": R.fit_logistic(rows.q.to_numpy()[~supported], rows.label.to_numpy()[~supported])}


def user_aucs(rows, score):
    return {int(u): roc_auc(g.label.to_numpy(), score[g.index.to_numpy()]) for u, g in rows.groupby("userId", sort=True)}


def main():
    dh = design_sha()
    movies, ratings, splits = X.load_all()
    assert X.background_identical(splits)
    split = splits[0]
    rows, blog, fd = prepare(movies, split)
    assert len(rows) == 12517 and rows.userId.nunique() == 130
    supported = np.zeros(len(rows), bool)
    for f, d in fd.items():
        ne = d["inputs"].sum(axis=1) > 0
        supported[d["row_index"]] = (d["row_col"] >= 0) & ne[d["row_uidx"]]
    jobs = [{"config": c, "seed": s, "fold": f, "X": d["matrix"].X, "inputs": d["inputs"], "row_uidx": d["row_uidx"],
             "row_col": d["row_col"]} for c in R.CONFIGS for s in R.TRAIN_SEEDS for f, d in fd.items()]
    t0 = time.time()
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        res = list(pool.imap_unordered(R.fold_job, jobs))
    wall = time.time() - t0

    # assemble OOF RecVAE scores: S[(c, s, e)] over all 12,517 rows
    S = {(c, s, e): np.full(len(rows), np.nan) for c in R.CONFIGS for s in R.TRAIN_SEEDS for e in R.EPOCH_GRID}
    jlog = []
    for r in res:
        d = fd[r["fold"]]
        for e, sc in r["scores"].items():
            S[(r["config"], r["seed"], e)][d["row_index"]] = sc
        jlog.append({k: r[k] for k in ("config", "seed", "fold")} | {"log": r["log"]})
    for k, v in S.items():
        assert np.array_equal(np.isfinite(v), supported), k

    cal, auc_rows = {}, []
    for (c, s, e), sc in S.items():
        cal[(c, s, e)] = calibrate(rows, sc, supported)
        comb = np.where(supported, cal[(c, s, e)]["recvae"]["a0"] + cal[(c, s, e)]["recvae"]["a1"] * np.nan_to_num(sc),
                        cal[(c, s, e)]["fallback"]["a0"] + cal[(c, s, e)]["fallback"]["a1"] * rows.q.to_numpy())
        auc_rows += [{"config": c, "train_seed": s, "epoch": e, "userId": u, "auc": a} for u, a in user_aucs(rows, comb).items()]
    A = pd.DataFrame(auc_rows)
    ul = A.groupby(["config", "epoch", "userId"]).auc.mean().reset_index()
    oof = ul.groupby(["config", "epoch"]).auc.mean()
    sel_epoch = {c: max(R.EPOCH_GRID, key=lambda e: (float(oof.loc[(c, e)]), -e)) for c in R.CONFIGS}
    order = list(R.CONFIGS)
    primary = max(order, key=lambda c: (float(oof.loc[(c, sel_epoch[c])]), -order.index(c)))
    quality_oof = float(np.mean(list(user_aucs(rows, rows.q.to_numpy()).values())))

    np.savez_compressed(OUT / "background_oof_scores.npz", userId=rows.userId.to_numpy(), fold=rows.fold.to_numpy(),
                        movieId=rows.movieId.to_numpy(), label=rows.label.to_numpy(), q=rows.q.to_numpy(),
                        supported=supported, **{f"s_{c}_seed{s}_ep{e}": v for (c, s, e), v in S.items()})
    A.to_csv(OUT / "background_oof_auc_per_user.csv", index=False)
    per_seed = A.groupby(["config", "train_seed", "epoch"]).auc.mean()
    fold_meta = {int(f): {"training_users": int(len(d["matrix"].users)), "vocabulary": int(len(d["matrix"].items)),
                          "likes": d["matrix"].n_likes, "query_rows": int(len(d["row_index"])),
                          "fold_users": int(len(d["users"])),
                          "empty_support_inputs": int((d["inputs"].sum(axis=1) == 0).sum()),
                          "support_in_vocab_share": float(d["inputs"].sum() / (R.BUDGET * len(d["users"])))}
                 for f, d in fd.items()}
    out = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "design_sha256": dh, "epoch_grid": list(R.EPOCH_GRID),
           "configs": R.CONFIGS, "train_seeds": list(R.TRAIN_SEEDS), "b20_rows": blog,
           "rows": int(len(rows)), "users": int(rows.userId.nunique()),
           "supported_row_share": float(supported.mean()),
           "supported_row_share_by_label": {"liked": float(supported[rows.label == 1].mean()),
                                            "low_rated": float(supported[rows.label == 0].mean())},
           "fold_models": fold_meta,
           "oof_mean_auc": {c: {str(e): float(oof.loc[(c, e)]) for e in R.EPOCH_GRID} for c in R.CONFIGS},
           "oof_mean_auc_per_train_seed": {c: {str(s): {str(e): float(per_seed.loc[(c, s, e)]) for e in R.EPOCH_GRID}
                                               for s in R.TRAIN_SEEDS} for c in R.CONFIGS},
           "quality_oof_mean_auc_reference": quality_oof,
           "selected_epoch": sel_epoch, "primary_config": primary,
           "calibration_at_selected_epoch": {c: {str(s): cal[(c, s, sel_epoch[c])] for s in R.TRAIN_SEEDS} for c in R.CONFIGS},
           "calibration_flags_all_checkpoints": {f"{c}_seed{s}_ep{e}": [v["recvae"]["flag"], v["fallback"]["flag"]]
                                                 for (c, s, e), v in cal.items() if v["recvae"]["flag"] or v["fallback"]["flag"]},
           "wall_seconds": wall, "workers": WORKERS}
    (OUT / "background_selection.json").write_text(json.dumps(out, indent=2))
    (LOGS / "background_training_log.json").write_text(json.dumps(sorted(jlog, key=lambda j: (j["config"], j["seed"], j["fold"]))))
    print(json.dumps({k: out[k] for k in ("oof_mean_auc", "selected_epoch", "primary_config", "supported_row_share",
                                          "quality_oof_mean_auc_reference", "calibration_flags_all_checkpoints",
                                          "wall_seconds")}, indent=1))


if __name__ == "__main__":
    main()
