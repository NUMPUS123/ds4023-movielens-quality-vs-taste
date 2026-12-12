"""EXPLORATORY / PRE-FIX (2026-11-18/19). Not part of the official E1/E2 pipeline.
Results from this script are validation-only exploration under the legacy in-sample
training protocol and must not be reported as corrected results.

Rev3 handoff integration test. VALIDATION USERS ONLY; no final-test measurements."""
import argparse
import pandas as pd
from data import load_movielens, make_split, make_synthetic_movielens
from models import make_model
from evaluate import evaluate_users, summarize, paired_user_comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic', action='store_true', help='test pipeline without downloading MovieLens')
    args = parser.parse_args()
    if args.synthetic:
        movies, ratings = make_synthetic_movielens(n_users=80, n_movies=500, seed=0)
    else:
        movies, ratings = load_movielens('data/ml-latest-small')

    splits = {seed: make_split(movies, ratings, seed=seed) for seed in (0, 1, 2)}
    e1 = []
    for seed, split in splits.items():
        users = split.eligible_users(budget=20, role='validation')[:4]
        for name in ('mean_rating', 'euclidean'):
            factory = lambda name=name: make_model(name)
            e1.append(evaluate_users(split, factory, users, budget=20, label=name))
    e1_df = pd.concat(e1, ignore_index=True)
    print('E1 validation-only smoke test:')
    print(summarize(e1_df)[['label', 'mean', 'n_users']].to_string(index=False))
    print('Paired result:', paired_user_comparison(e1_df, 'mean_rating', 'euclidean', budget=20, n_boot=300)['mean_diff'])

    e2 = []
    for seed, split in splits.items():
        users = split.matched_users(role='validation')[:4]
        for budget in (10, 20, 40):
            e2.append(evaluate_users(split, lambda: make_model('euclidean'),
                                     users, budget=budget, label='euclidean'))
    e2_df = pd.concat(e2, ignore_index=True)
    print('\nE2 validation-only smoke test:')
    print(summarize(e2_df)[['budget', 'mean', 'n_users']].to_string(index=False))
    assert not set(e1_df['role']) - {'validation'}
    assert not set(e2_df['role']) - {'validation'}
    print('\nPASS: no test-user accesses; model and evaluation interfaces work.')


if __name__ == '__main__':
    main()
