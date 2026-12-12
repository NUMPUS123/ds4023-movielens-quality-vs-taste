"""Final figures for the extension report, drawn only from results/*.csv (no scoring, outside the freeze).

    python extensions/fine_genre/make_figures.py
"""

import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REP = Path(__file__).resolve().parent / "results"
NAVY, PURPLE = "#1A1A3E", "#8641DF"


def ci(c):
    return ast.literal_eval(c) if isinstance(c, str) else c


def fig1():
    comp = pd.read_csv(REP / "compare_e1_test_paired.csv")
    a = comp[comp["type"].str.startswith("a.")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 0.45 * len(a) + 1.4))
    for i, r in a.iterrows():
        lo, hi = ci(r["ci_boot"])
        col = PURPLE if "selected" in r["type"] else NAVY
        ax.errorbar(r["mean_diff"], i, xerr=[[r["mean_diff"] - lo], [hi - r["mean_diff"]]], fmt="o", color=col, capsize=3)
    ax.set_yticks(range(len(a)), [f"{r['fine']}  vs  {r['coarse']}" + ("  [selected]" if "selected" in r["type"] else "")
                                  for _, r in a.iterrows()], fontsize=8)
    ax.axvline(0, color="#999", lw=1, ls="--")
    ax.invert_yaxis()
    ax.set_xlabel("fine − coarse, paired AUC difference\n(95% bootstrap CI over 173 users)", fontsize=9)
    ax.set_title("E1 test, L20 — exploratory", fontsize=11)
    fig.tight_layout()
    fig.savefig(REP / "fig_e1_fine_minus_coarse.png", dpi=150)


def fig3():
    comp = pd.read_csv(REP / "compare_e1_test_paired.csv")
    fine = comp[comp["type"].str.startswith("b. ")]
    coarse = comp[comp["type"].str.startswith("b′")].drop_duplicates("coarse").set_index("coarse")
    twin = {"Euclidean all": "Euclidean full8", "Hybrid all+q": "Hybrid full8+q",
            "Hybrid genres_year_pop+q": "Hybrid content7+q", "Hybrid genres_year+q": "Hybrid content6+q",
            "LearnedQuad all+q λ=100": "LearnedQuad full8+q", "LearnedQuad all+q λ=0": "LearnedQuad full8+q ridge0",
            "LearnedQuad all+q nonneg": "LearnedQuad full8+q nonneg", "LearnedQuad genres_year+q": "LearnedQuad content6+q"}
    rows = [(f, twin[f]) for f in fine["fine"] if f in twin and f != "Euclidean all"]
    fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(rows) + 1.4))
    for i, (f, c) in enumerate(rows):
        for r, col, dy, lab in ((fine.set_index("fine").loc[f], PURPLE, -0.12, "fine"), (coarse.loc[c], NAVY, 0.12, "coarse")):
            lo, hi = ci(r["ci_boot"])
            ax.errorbar(r["mean_diff"], i + dy, xerr=[[r["mean_diff"] - lo], [hi - r["mean_diff"]]], fmt="o", color=col,
                        capsize=3, label=lab if i == 0 else None)
    ax.set_yticks(range(len(rows)), [f"{f}  /  {c}" for f, c in rows], fontsize=8)
    ax.axvline(0, color="#999", lw=1, ls="--")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    ax.set_xlabel("model − Quality, paired AUC difference (95% bootstrap CI over 173 users)", fontsize=9)
    ax.set_title("E1 test, L20 — value of personalisation beyond quality, fine vs coarse (exploratory)", fontsize=10)
    fig.tight_layout()
    fig.savefig(REP / "fig_e1_personalised_minus_quality.png", dpi=150)


if __name__ == "__main__":
    fig1()
    fig3()
    print("figures written to", REP)
