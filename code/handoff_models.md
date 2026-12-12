# Model handoff

Use `official_models.make_official_model` for E1/E2. Read `MODEL_TRAINING_PROTOCOL.md` for training and `HANDOFF_MEMBER3_MEMBER4.md` for execution.

Official trained models: hybrid_full8, hybrid_content6, hybrid_content7, learned_quadratic_full8, learned_quadratic_full8_nonneg, learned_quadratic_content6. Pass the coefficient store and budget explicitly; pass ridge=100 for the selected Learned Quadratic model.

Evaluation baselines: mean_rating, popularity, euclidean. The optional mahalanobis model is retained for legacy exploration only.

Every model exposes fit(X_pos).score(X_items); higher scores mean stronger predicted preference. Do not use legacy exploratory coefficients as official results.
