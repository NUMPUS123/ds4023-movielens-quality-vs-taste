# E1 - final test evaluation

Run 2026-12-12 13:53:57 with the configuration frozen at 2026-11-19 17:56:37 (Hybrid distance full8, learned-quadratic ridge 100). Budget L20; seeds (0, 1, 2); test users eligible at L20: 173. AUC averaged over seeds within user.

| label | mean | median | sd | se | n_users |
|---|---|---|---|---|---|
| LearnedQuad full8+q nonneg | 0.765 | 0.779 | 0.140 | 0.011 | 173 |
| LearnedQuad full8+q ridge0 | 0.765 | 0.779 | 0.140 | 0.011 | 173 |
| LearnedQuad full8+q | 0.764 | 0.781 | 0.142 | 0.011 | 173 |
| LearnedQuad content6+q | 0.758 | 0.778 | 0.145 | 0.011 | 173 |
| Hybrid full8+q | 0.754 | 0.778 | 0.146 | 0.011 | 173 |
| Hybrid content7+q | 0.753 | 0.779 | 0.144 | 0.011 | 173 |
| Hybrid content6+q | 0.749 | 0.775 | 0.149 | 0.011 | 173 |
| Quality (mean_rating) | 0.749 | 0.774 | 0.151 | 0.011 | 173 |
| Euclidean full8 | 0.664 | 0.662 | 0.135 | 0.010 | 173 |
| Popularity | 0.636 | 0.631 | 0.144 | 0.011 | 173 |

## Pre-declared contrasts (C1, C2 primary)

| comparison | n users | mean diff | 95% bootstrap CI | 95% t-CI | users better / worse |
|---|---|---|---|---|---|
| Hybrid full8+q − Quality (mean_rating) | 173 | +0.006 | [-0.001, +0.013] | [-0.001, +0.013] | 83 / 84 |
| LearnedQuad full8+q − Hybrid full8+q | 173 | +0.009 | [+0.004, +0.015] | [+0.004, +0.015] | 98 / 66 |
| Hybrid full8+q − Hybrid content6+q | 173 | +0.006 | [-0.000, +0.012] | [-0.001, +0.012] | 80 / 83 |
| Euclidean full8 − Quality (mean_rating) | 173 | -0.085 | [-0.107, -0.061] | [-0.108, -0.062] | 39 / 132 |
| LearnedQuad full8+q − Quality (mean_rating) | 173 | +0.015 | [+0.006, +0.024] | [+0.006, +0.024] | 98 / 68 |
| LearnedQuad full8+q nonneg − LearnedQuad full8+q ridge0 | 173 | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | 0 / 0 |

Intervals are descriptive; no significance test or multiple-comparison correction was applied.

Figure: reports/e1_models.png
