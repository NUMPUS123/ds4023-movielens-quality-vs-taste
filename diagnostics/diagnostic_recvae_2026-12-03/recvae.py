"""RecVAE (Shenbin et al., WSDM 2020) for the DS4023 diagnostic: model, like matrix, training, scoring, calibration.

Re-implementation adapted from the authors' code: https://github.com/ilya-shenbin/RecVAE, master commit
05fdd528a3c973bc125ad001cdf34af526ad78d9, files model.py and run.py. Copyright the RecVAE authors, Apache License 2.0
(copy in reference/authors_master_05fdd528/LICENSE).

Kept from that code: the encoder (L2 norm, dropout, 5 dense layers, swish, LayerNorm eps 0.1), the linear decoder,
the composite prior (3/20 N(0,I) + 3/4 old posterior + 1/10 N(0, e^10 I)), beta = gamma*|x|, the multinomial
likelihood, and alternating training (3 encoder passes with dropout 0.5, prior update, 1 decoder pass with dropout 0).

Changed (DESIGN.md section 4):
- sizes, batch size and seeds;
- CPU determinism;
- the mu/logvar prior constants are buffers rather than frozen nn.Parameters (same values, no gradients);
- per-run numpy generators instead of the global numpy RNG for shuffling;
- epoch selection on background out-of-fold rows;
- within-candidate-set scoring with a calibrated Quality fallback.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "ds4023_project_hybrid"
if str(FINAL) not in sys.path:
    sys.path.insert(0, str(FINAL))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
import torch                                                         # noqa: E402
from torch import nn                                                 # noqa: E402
from torch.nn import functional as F                                 # noqa: E402

# ---------------------------------------------------------------- fixed settings (DESIGN.md sections 3, 6, 7)
CONFIGS = {"A": {"hidden": 128, "latent": 32, "gamma": 0.005},
           "B": {"hidden": 128, "latent": 32, "gamma": 0.01},
           "C": {"hidden": 64, "latent": 16, "gamma": 0.005},
           "D": {"hidden": 64, "latent": 16, "gamma": 0.01}}
TRAIN_SEEDS = (1, 2, 3)
EPOCH_GRID = (25, 50, 100, 200, 400)
BATCH = 64
LR = 5e-4
DROPOUT = 0.5
N_ENC, N_DEC = 3, 1
MIN_LIKES = 5
MIXTURE = (3 / 20, 3 / 4, 1 / 10)
WIDE_LOGVAR = 10.0
LN_EPS = 0.1
BUDGET = 20
FINAL_SEED_OFFSET = 99


def set_determinism():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def torch_seed(train_seed: int, fold: int | None) -> int:
    return 1000 * train_seed + (FINAL_SEED_OFFSET if fold is None else fold)


# ---------------------------------------------------------------- model (authors' model.py, adapted)
def swish(x):
    return x.mul(torch.sigmoid(x))


def log_norm_pdf(x, mu, logvar):
    return -0.5 * (logvar + np.log(2 * np.pi) + (x - mu).pow(2) / logvar.exp())


class Encoder(nn.Module):
    def __init__(self, hidden_dim, latent_dim, input_dim, eps=LN_EPS):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.ln4 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)
        self.ln5 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x, dropout_rate):
        norm = x.pow(2).sum(dim=-1).sqrt()
        x = x / norm[:, None]
        x = F.dropout(x, p=dropout_rate, training=self.training)
        h1 = self.ln1(swish(self.fc1(x)))
        h2 = self.ln2(swish(self.fc2(h1) + h1))
        h3 = self.ln3(swish(self.fc3(h2) + h1 + h2))
        h4 = self.ln4(swish(self.fc4(h3) + h1 + h2 + h3))
        h5 = self.ln5(swish(self.fc5(h4) + h1 + h2 + h3 + h4))
        return self.fc_mu(h5), self.fc_logvar(h5)


class CompositePrior(nn.Module):
    def __init__(self, hidden_dim, latent_dim, input_dim, mixture_weights=MIXTURE):
        super().__init__()
        self.mixture_weights = tuple(mixture_weights)
        self.register_buffer("mu_prior", torch.zeros(1, latent_dim))
        self.register_buffer("logvar_prior", torch.zeros(1, latent_dim))
        self.register_buffer("logvar_uniform_prior", torch.full((1, latent_dim), WIDE_LOGVAR))
        self.encoder_old = Encoder(hidden_dim, latent_dim, input_dim)
        self.encoder_old.requires_grad_(False)

    def forward(self, x, z):
        post_mu, post_logvar = self.encoder_old(x, 0)
        stnd_prior = log_norm_pdf(z, self.mu_prior, self.logvar_prior)
        post_prior = log_norm_pdf(z, post_mu, post_logvar)
        unif_prior = log_norm_pdf(z, self.mu_prior, self.logvar_uniform_prior)
        gaussians = [g.add(np.log(w)) for g, w in zip([stnd_prior, post_prior, unif_prior], self.mixture_weights)]
        return torch.logsumexp(torch.stack(gaussians, dim=-1), dim=-1)


class RecVAE(nn.Module):
    def __init__(self, hidden_dim, latent_dim, input_dim):
        super().__init__()
        self.encoder = Encoder(hidden_dim, latent_dim, input_dim)
        self.prior = CompositePrior(hidden_dim, latent_dim, input_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        return mu

    def forward(self, user_ratings, gamma, dropout_rate):
        """(mll, kld, negative_elbo, internals); the authors' gamma branch (beta_u = gamma * |x_u|)."""
        mu, logvar = self.encoder(user_ratings, dropout_rate=dropout_rate)
        z = self.reparameterize(mu, logvar)
        x_pred = self.decoder(z)
        kl_weight = gamma * user_ratings.sum(dim=-1)
        mll = (F.log_softmax(x_pred, dim=-1) * user_ratings).sum(dim=-1).mean()
        kld = (log_norm_pdf(z, mu, logvar) - self.prior(user_ratings, z)).sum(dim=-1).mul(kl_weight).mean()
        return mll, kld, -(mll - kld), {"mu": mu, "logvar": logvar, "z": z, "x_pred": x_pred}

    def update_prior(self):
        self.prior.encoder_old.load_state_dict({k: v.clone() for k, v in self.encoder.state_dict().items()})

    @torch.no_grad()
    def log_pi(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic inference: posterior mean mu, no dropout; log softmax over the vocabulary."""
        was = self.training
        self.eval()
        mu, _ = self.encoder(x, dropout_rate=0)
        out = F.log_softmax(self.decoder(mu), dim=-1)
        self.train(was)
        return out


def n_trainable(model: RecVAE) -> int:
    return int(sum(p.numel() for p in list(model.encoder.parameters()) + list(model.decoder.parameters())))


# ---------------------------------------------------------------- binary like matrix (DESIGN.md sections 3, 5)
class LikeMatrix:
    """Users (>= MIN_LIKES likes) x vocabulary (movies liked by >= 1 kept user); entry 1 iff rating >= pos_threshold."""

    def __init__(self, ratings: pd.DataFrame, pos_threshold: float, min_likes: int = MIN_LIKES):
        liked = ratings.loc[ratings["rating"] >= pos_threshold, ["userId", "movieId"]].drop_duplicates()
        cnt = liked.groupby("userId").size()
        liked = liked[liked["userId"].isin(cnt.index[cnt >= min_likes])]
        self.users = np.sort(liked["userId"].unique()).astype(np.int64)
        self.items = np.sort(liked["movieId"].unique()).astype(np.int64)
        self.col = {int(m): j for j, m in enumerate(self.items)}
        X = np.zeros((len(self.users), len(self.items)), dtype=np.float32)
        X[np.searchsorted(self.users, liked["userId"].to_numpy()), np.searchsorted(self.items, liked["movieId"].to_numpy())] = 1.0
        self.X = X
        self.n_likes = int(X.sum())

    def supported(self, movie_ids) -> np.ndarray:
        return np.array([int(m) in self.col for m in movie_ids], dtype=bool)

    def vector(self, history) -> np.ndarray:
        """Indicator of history ∩ vocabulary (history movies outside the vocabulary are dropped)."""
        v = np.zeros(len(self.items), dtype=np.float32)
        idx = [self.col[int(m)] for m in history if int(m) in self.col]
        v[idx] = 1.0
        return v

    def columns(self, movie_ids) -> np.ndarray:
        """column index or -1 for unsupported movies."""
        return np.array([self.col.get(int(m), -1) for m in movie_ids], dtype=np.int64)


# ---------------------------------------------------------------- training (authors' run.py loop, adapted)
def _pass(model, X, rng, opt, gamma, dropout, batch=BATCH):
    model.train()
    idx = rng.permutation(X.shape[0])
    s_mll = s_kld = 0.0
    nb = 0
    for st in range(0, len(idx), batch):
        xb = X[idx[st:st + batch]]
        model.zero_grad(set_to_none=True)
        mll, kld, loss, _ = model(xb, gamma=gamma, dropout_rate=dropout)
        loss.backward()
        opt.step()
        s_mll += mll.detach().item()
        s_kld += kld.detach().item()
        nb += 1
    return s_mll / nb, s_kld / nb


def train(X: np.ndarray, cfg: dict, seed: int, max_epochs: int, checkpoints=(), on_checkpoint=None):
    """Train RecVAE on matrix X (users x items) for max_epochs; call on_checkpoint(epoch, model) at checkpoints.

    Returns (model, log). One epoch = N_ENC encoder passes (dropout 0.5) -> update_prior -> N_DEC decoder passes (dropout 0).
    """
    set_determinism()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    model = RecVAE(cfg["hidden"], cfg["latent"], X.shape[1])
    opt_enc = torch.optim.Adam(model.encoder.parameters(), lr=LR)
    opt_dec = torch.optim.Adam(model.decoder.parameters(), lr=LR)
    log = {"epoch": [], "enc_mll": [], "enc_kld": [], "dec_mll": [], "seconds": []}
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        em = ek = 0.0
        for _ in range(N_ENC):
            m, k = _pass(model, Xt, rng, opt_enc, cfg["gamma"], DROPOUT)
            em += m / N_ENC
            ek += k / N_ENC
        model.update_prior()
        dm = 0.0
        for _ in range(N_DEC):
            m, _k = _pass(model, Xt, rng, opt_dec, cfg["gamma"], 0.0)
            dm += m / N_DEC
        log["epoch"].append(epoch)
        log["enc_mll"].append(em)
        log["enc_kld"].append(ek)
        log["dec_mll"].append(dm)
        log["seconds"].append(time.perf_counter() - t0)
        if epoch in checkpoints and on_checkpoint is not None:
            on_checkpoint(epoch, model)
    log["train_seconds"] = time.perf_counter() - t0
    log["n_trainable"] = n_trainable(model)
    return model, log


def log_pi_np(model: RecVAE, inputs: np.ndarray) -> np.ndarray:
    """log pi for each input row (float64 copy); rows with no item must not be passed (L2 norm of 0)."""
    assert inputs.ndim == 2 and (inputs.sum(axis=1) > 0).all()
    return model.log_pi(torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32))).numpy().astype(np.float64)


# ---------------------------------------------------------------- calibration (DESIGN.md section 7)
def fit_logistic(x, y, max_iter=100, tol=1e-12) -> dict:
    """Unpenalised 1-D logistic regression y ~ a0 + a1 x by Newton-Raphson on the standardised feature."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m, sd = float(x.mean()), float(x.std())
    if not np.isfinite(sd) or sd == 0:
        return {"a0": float(np.log(y.mean() / (1 - y.mean()))), "a1": 0.0, "converged": False, "iters": 0,
                "n": int(len(x)), "flag": "zero_variance_feature"}
    Z = np.column_stack([np.ones_like(x), (x - m) / sd])
    b = np.zeros(2)
    conv, it = False, 0
    for it in range(1, max_iter + 1):
        p = 1 / (1 + np.exp(-(Z @ b)))
        g = Z.T @ (y - p)
        H = (Z * (p * (1 - p))[:, None]).T @ Z
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < tol:
            conv = True
            break
    a1 = b[1] / sd
    a0 = b[0] - b[1] * m / sd
    flag = None if conv and a1 > 0 else ("nonpositive_slope" if conv else "not_converged")
    return {"a0": float(a0), "a1": float(a1), "converged": conv, "iters": it, "n": int(len(x)), "flag": flag,
            "feature_mean": m, "feature_sd": sd}


def combine(s, q, supported, hist_empty: bool, cal: dict) -> np.ndarray:
    """Combined log-odds score: a0 + a1*s for supported candidates, b0 + b1*q otherwise (or for every candidate
    when the history has no in-vocabulary movie)."""
    s, q, supported = np.asarray(s, float), np.asarray(q, float), np.asarray(supported, bool)
    fb = cal["fallback"]["a0"] + cal["fallback"]["a1"] * q
    if hist_empty:
        return fb
    rv = cal["recvae"]["a0"] + cal["recvae"]["a1"] * np.where(supported, s, 0.0)
    return np.where(supported, rv, fb)


# ---------------------------------------------------------------- parallel jobs (spawned workers import this module)
def fold_job(job: dict) -> dict:
    """Background fold model: train on job['X'] and score the held-out fold's B20 Query rows at every EPOCH_GRID
    checkpoint. Returns RecVAE log-pi per row (NaN where the row is unsupported or the Support is empty)."""
    inputs, uidx, col = job["inputs"], job["row_uidx"], job["row_col"]
    nonempty = inputs.sum(axis=1) > 0
    rows_ok = (col >= 0) & nonempty[uidx]
    out = {}

    def at(epoch, model):
        lp = np.full((len(inputs), inputs.shape[1]), np.nan)
        lp[nonempty] = log_pi_np(model, inputs[nonempty])
        s = np.full(len(col), np.nan)
        s[rows_ok] = lp[uidx[rows_ok], col[rows_ok]]
        out[epoch] = s

    _, log = train(job["X"], CONFIGS[job["config"]], torch_seed(job["seed"], job["fold"]), max(EPOCH_GRID),
                   checkpoints=EPOCH_GRID, on_checkpoint=at)
    return {"config": job["config"], "seed": job["seed"], "fold": job["fold"], "scores": out, "log": log}


def final_job(job: dict) -> dict:
    """Final model on all background users for exactly job['epochs'] epochs; returns the state dict and the log."""
    model, log = train(job["X"], CONFIGS[job["config"]], torch_seed(job["seed"], None), job["epochs"])
    return {"config": job["config"], "seed": job["seed"], "state_dict": model.state_dict(), "log": log}


def load_model(ckpt: dict) -> RecVAE:
    cfg = ckpt["config_values"]
    m = RecVAE(cfg["hidden"], cfg["latent"], len(ckpt["items"]))
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m
