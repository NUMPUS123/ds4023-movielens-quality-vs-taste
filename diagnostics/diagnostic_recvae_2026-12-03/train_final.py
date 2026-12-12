"""Final models (DESIGN.md section 8): each configuration x training seed trained from scratch on all background users
with >= 5 likes for exactly the background-selected epoch count. No validation or test user is read.

    python -B train_final.py      # -> checkpoints/recvae_<config>_seed<s>.pt, logs/final_training_log.json
"""

import hashlib
import json
import multiprocessing as mp
import sys
import time

sys.dont_write_bytecode = True
import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402

import recvae as R                                                   # noqa: E402
import experiments as X                                              # noqa: E402
from background_select import design_sha                             # noqa: E402

CK = R.HERE / "checkpoints"


def main():
    dh = design_sha()
    sel_path = R.HERE / "outputs" / "background_selection.json"
    sel = json.loads(sel_path.read_text())
    sel_sha = hashlib.sha256(sel_path.read_bytes()).hexdigest()
    movies, ratings, splits = X.load_all()
    assert X.background_identical(splits)
    split = splits[0]
    M = R.LikeMatrix(split.background_ratings, split.config.pos_threshold)
    assert set(M.users.tolist()) <= set(split.background_users)
    jobs = [{"config": c, "seed": s, "epochs": int(sel["selected_epoch"][c]), "X": M.X} for c in R.CONFIGS for s in R.TRAIN_SEEDS]
    t0 = time.time()
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = list(pool.map(R.final_job, jobs))
    log, sums = [], []
    for r in res:
        c, s = r["config"], r["seed"]
        ck = {"config": c, "config_values": R.CONFIGS[c], "train_seed": s, "torch_seed": R.torch_seed(s, None),
              "epochs": int(sel["selected_epoch"][c]), "items": M.items, "users": M.users,
              "calibration": sel["calibration_at_selected_epoch"][c][str(s)], "state_dict": r["state_dict"],
              "n_trainable": r["log"]["n_trainable"], "train_seconds": r["log"]["train_seconds"],
              "design_sha256": dh, "background_selection_sha256": sel_sha,
              "settings": {"batch": R.BATCH, "lr": R.LR, "dropout": R.DROPOUT, "n_enc": R.N_ENC, "n_dec": R.N_DEC,
                           "min_likes": R.MIN_LIKES, "mixture": R.MIXTURE, "wide_logvar": R.WIDE_LOGVAR,
                           "ln_eps": R.LN_EPS, "torch": torch.__version__}}
        p = CK / f"recvae_{c}_seed{s}.pt"
        torch.save(ck, p)
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
        log.append({"config": c, "train_seed": s, "epochs": ck["epochs"], "n_trainable": ck["n_trainable"],
                    "train_seconds": ck["train_seconds"], "training_users": int(len(M.users)),
                    "vocabulary": int(len(M.items)), "likes": M.n_likes, "loss": r["log"]})
    (CK / "CHECKPOINTS.sha256").write_text("\n".join(sorted(sums, key=lambda x: x[66:])) + "\n")
    (R.HERE / "logs" / "final_training_log.json").write_text(json.dumps(
        {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "design_sha256": dh, "background_selection_sha256": sel_sha,
         "wall_seconds": time.time() - t0, "models": sorted(log, key=lambda d: (d["config"], d["train_seed"]))}))
    for d in sorted(log, key=lambda d: (d["config"], d["train_seed"])):
        print(d["config"], d["train_seed"], "epochs", d["epochs"], "params", d["n_trainable"],
              f"{d['train_seconds']:.1f}s", "final enc_mll", round(d["loss"]["enc_mll"][-1], 2),
              "kld", round(d["loss"]["enc_kld"][-1], 3))
    print("background_selection.json sha256", sel_sha)


if __name__ == "__main__":
    main()
