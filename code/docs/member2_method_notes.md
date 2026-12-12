# Member 2 — Current model methods

The official models use the original eight movie features directly.

- Quality: background smoothed mean rating q.
- Euclidean: negative squared distance to the user's liked-movie centroid.
- Hybrid: alpha times squared distance + beta times q + bias.
- Learned Quadratic: negative weighted per-feature squared deviations + beta times q + bias.
- Popularity: background rating-count feature.

Global coefficients are fitted separately for budgets 10, 20 and 40 using Part 1's cross-fitted Support/Query rows. Validation selects the Hybrid feature subset and Learned Quadratic ridge penalty. The shipped selection is full8 and ridge=100. Unconstrained weights define a quadratic score, not necessarily a metric.

See `MODEL_TRAINING_PROTOCOL.md` for the exact protocol, `official_models.py` for the model factory and `reports/report_draft.md` for final results. `models.py` also retains the optional full Mahalanobis baseline for legacy exploration; it is not part of E1/E2.
