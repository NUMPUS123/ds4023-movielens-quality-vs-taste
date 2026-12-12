# User-balanced OLS — L20 validation results (diagnostic, exploratory)

Run 2026-11-30 13:06:53. 67 validation users, seeds [0, 1, 2] averaged within user; training: 12517 background Query rows from 130 users. No test user scored. Original baselines reproduce the frozen values (max |Δ| = 1.1e-16).

## Mean user-level AUC (full precision)

| model | mean AUC |
|---|---|
| Original Hybrid full8 λ=0 | 0.7064664141 |
| Original LQ full8 λ=0 | 0.7133098187 |
| Original LQ full8 λ=10 | 0.7136450010 |
| Original LQ full8 λ=100 | 0.7145802689 |
| Original LQ full8 λ=1000 | 0.7116223829 |
| UserBal Hybrid full8 λ=0 | 0.7058550432 |
| UserBal LQ full8 λ=0 | 0.7069201857 |
| UserBal LQ full8 λ=10 | 0.7071267896 |
| UserBal LQ full8 λ=100 | 0.7082749125 |
| UserBal LQ full8 λ=1000 | 0.7096607387 |

## A. Fixed-λ comparisons (no selection)

**Primary**

| comparison | users | mean diff | 95% bootstrap CI | improved / worsened / tied |
|---|---|---|---|---|
| UserBal LQ full8 λ=100 − Original LQ full8 λ=100 | 67 | -0.006305 | [-0.0139, +0.0014] | 23 / 41 / 3 |

**Secondary: Hybrid full8, λ = 0**

| comparison | users | mean diff | 95% bootstrap CI | improved / worsened / tied |
|---|---|---|---|---|
| UserBal Hybrid full8 λ=0 − Original Hybrid full8 λ=0 | 67 | -0.000611 | [-0.0033, +0.0018] | 31 / 27 / 9 |

**Secondary: Learned Quadratic at each grid λ (same λ on both sides)**

| comparison | users | mean diff | 95% bootstrap CI | improved / worsened / tied |
|---|---|---|---|---|
| UserBal LQ full8 λ=0 − Original LQ full8 λ=0 | 67 | -0.006390 | [-0.0142, +0.0014] | 27 / 40 / 0 |
| UserBal LQ full8 λ=10 − Original LQ full8 λ=10 | 67 | -0.006518 | [-0.0144, +0.0014] | 26 / 40 / 1 |
| UserBal LQ full8 λ=100 − Original LQ full8 λ=100 | 67 | -0.006305 | [-0.0139, +0.0014] | 23 / 41 / 3 |
| UserBal LQ full8 λ=1000 − Original LQ full8 λ=1000 | 67 | -0.001962 | [-0.0086, +0.0046] | 34 / 31 / 2 |

## B. Validation-selected result (selection uses these users: optimistic)

| λ | user-balanced LQ mean AUC |
|---|---|
| 0 | 0.7069201857 |
| 10 | 0.7071267896 |
| 100 | 0.7082749125 |
| 1000 | 0.7096607387 |

Selected λ = **1000** (rule: max mean AUC rounded to 6 decimals, ties → smaller λ). Compared with the original selected LQ (λ = 100):

| comparison | users | mean diff | 95% bootstrap CI | improved / worsened / tied |
|---|---|---|---|---|
| UserBal LQ full8 λ=1000 − Original LQ full8 λ=100 | 67 | -0.004920 | [-0.0138, +0.0037] | 32 / 32 / 3 |

## Coefficients at B20 (layout [w1..w8, β, b] / [α, β, b])

| model | user-balanced | original |
|---|---|---|
| hybrid|full8|B20|ridge=0|nonneg=False | -0.0461, +0.2824, +3.8093 | -0.0652, +0.3461, +3.8359 |
| learned_quadratic|full8|B20|ridge=0|nonneg=False | +0.3106, +0.0008, +0.9482, +0.3173, +0.2564, +0.0535, +0.0414, +0.0361, +0.2772, +4.1852 | +0.4334, +0.3324, +0.7375, +0.2007, +0.2819, +0.0156, +0.0832, +0.0440, +0.3597, +4.2012 |
| learned_quadratic|full8|B20|ridge=10|nonneg=False | +0.3066, +0.0039, +0.9264, +0.3109, +0.2506, +0.0535, +0.0413, +0.0362, +0.2772, +4.1765 | +0.4260, +0.3292, +0.7162, +0.1959, +0.2747, +0.0156, +0.0831, +0.0442, +0.3594, +4.1907 |
| learned_quadratic|full8|B20|ridge=100|nonneg=False | +0.2743, +0.0239, +0.7683, +0.2629, +0.2081, +0.0536, +0.0409, +0.0372, +0.2776, +4.1122 | +0.3681, +0.3003, +0.5701, +0.1612, +0.2233, +0.0157, +0.0827, +0.0452, +0.3570, +4.1149 |
| learned_quadratic|full8|B20|ridge=1000|nonneg=False | +0.1284, +0.0423, +0.2894, +0.1052, +0.0770, +0.0531, +0.0389, +0.0423, +0.2699, +3.9024 | +0.1524, +0.1470, +0.1927, +0.0594, +0.0764, +0.0151, +0.0805, +0.0507, +0.3373, +3.8889 |
