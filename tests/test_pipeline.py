"""Smoke test: features plus XGBoost can learn a simple signal (beats a coin flip)."""
import numpy as np
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from features import build_features


def test_model_learns_a_simple_signal(make_loans):
    df = make_loans(3000, seed=3)
    rng = np.random.default_rng(3)
    p = 1 / (1 + np.exp(-(df["dti"].to_numpy() - 50) / 5))
    y = (rng.random(len(df)) < p).astype(int)

    X = build_features(df)
    model = XGBClassifier(n_estimators=50, max_depth=3, tree_method="hist")
    model.fit(X.iloc[:2000], y[:2000])
    auc = roc_auc_score(y[2000:], model.predict_proba(X.iloc[2000:])[:, 1])
    assert auc > 0.7
