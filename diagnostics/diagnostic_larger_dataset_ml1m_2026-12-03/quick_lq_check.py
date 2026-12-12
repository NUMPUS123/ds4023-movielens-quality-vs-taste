"""Quick look (validation only): frozen original LQ λ=100 and Quality on ML-1M; Part B recomputes the same numbers."""
import json
import sys

sys.dont_write_bytecode = True
import pandas as pd                                                  # noqa: E402

import ml1m_data as L                                                # noqa: E402
from background_training import TrainingConfig                      # noqa: E402
from evaluate import paired_user_comparison, roc_auc, summarize      # noqa: E402
from official_models import make_official_model                     # noqa: E402
from training import train_official                                  # noqa: E402

movies, ratings, splits = L.load_all()
store = train_official(movies, ratings, splits[0], TrainingConfig(), specs=[("learned_quadratic", "full8", 100.0, False)],
                       budgets=(20,))
tc = store.get("learned_quadratic", "full8", 20, 100.0)
recs = []
for t, sp in splits.items():
    for uid in sp.eligible_users(budget=20, role="validation"):
        u = sp.users[uid]
        Xh, Xt = sp.X(u.history(20)), sp.X(u.test_movie_ids)
        for lab, m in (("Quality", make_official_model("mean_rating")),
                       ("Original LQ λ=100", make_official_model("learned_quadratic_full8", store, budget=20, ridge=100.0))):
            recs.append({"seed": t, "userId": uid, "budget": 20, "label": lab, "auc": roc_auc(u.test_labels, m.fit(Xh).score(Xt))})
res = pd.DataFrame(recs)
s = summarize(res).set_index("label")
c = paired_user_comparison(res, "Original LQ λ=100", "Quality")
print(json.dumps({"b20_rows": tc.meta, "users": int(res.userId.nunique()),
                  "mean": {k: float(v) for k, v in s["mean"].items()}, "sd": {k: float(v) for k, v in s["sd"].items()},
                  "LQ_minus_Quality": {k: c[k] for k in ("mean_diff", "ci_boot", "a_better", "b_better", "ties")}}, indent=1))
