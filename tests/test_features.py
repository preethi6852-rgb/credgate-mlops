"""The shared feature function must give training and serving the same layout."""
import numpy as np

from features import build_features


def test_features_are_all_numeric(make_loans):
    X = build_features(make_loans())
    assert all(np.issubdtype(t, np.number) for t in X.dtypes)


def test_serving_layout_matches_training_layout(make_loans):
    cols = list(build_features(make_loans(200, seed=1)).columns)
    X = build_features(make_loans(1, seed=2), columns=cols)
    assert list(X.columns) == cols  # same names, same order


def test_unseen_category_is_ignored_not_a_crash(make_loans):
    cols = list(build_features(make_loans(100)).columns)
    odd = make_loans(1)
    odd["purpose"] = "never_seen_before"
    X = build_features(odd, columns=cols)
    assert list(X.columns) == cols
    assert X[[c for c in cols if c.startswith("purpose_")]].to_numpy().sum() == 0


def test_categories_missing_from_a_single_row_are_zero_filled(make_loans):
    cols = list(build_features(make_loans(200, seed=3)).columns)
    one = make_loans(1, seed=4)
    one["home_ownership"] = "RENT"
    X = build_features(one, columns=cols)
    assert X["home_ownership_RENT"].iloc[0] == 1.0
    assert X["home_ownership_OWN"].iloc[0] == 0.0
