"""The drift monitor must stay quiet on healthy traffic and fire on a real shift."""
import numpy as np
import pandas as pd

import drift
from features import CAT_COLS, NUM_COLS


def synthetic(n: int, seed: int, shift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(100, 15, n) for c in NUM_COLS})
    for c in CAT_COLS:
        df[c] = rng.choice(list("ABCDE"), n)
    if shift:
        for c in NUM_COLS[:4]:
            df[c] = df[c] + 40  # about 2.7 standard deviations
    return df


def test_psi_is_small_for_the_same_distribution():
    ref, cur = synthetic(20000, 0)["loan_amnt"], synthetic(1000, 1)["loan_amnt"]
    assert drift._psi_numeric(ref, cur) < 0.1


def test_psi_detects_a_numeric_shift():
    ref, cur = synthetic(20000, 0)["loan_amnt"], synthetic(1000, 1, shift=True)["loan_amnt"]
    assert drift._psi_numeric(ref, cur) > 0.2


def test_psi_detects_a_changed_category_mix():
    ref = pd.Series(list("ABCDE") * 2000)
    cur = pd.Series(["A"] * 900 + ["B"] * 100)
    assert drift._psi_categorical(ref, cur) > 0.2


def test_monitor_is_quiet_on_healthy_traffic(monkeypatch):
    monkeypatch.setattr(drift, "_REF", synthetic(20000, 0))
    res = drift.check_drift(synthetic(500, 1))
    assert res["n_drifted"] == 0
    assert not res["drift_detected"]


def test_monitor_fires_on_shifted_traffic(monkeypatch):
    monkeypatch.setattr(drift, "_REF", synthetic(20000, 0))
    res = drift.check_drift(synthetic(500, 1, shift=True))
    assert res["n_drifted"] >= 4
    assert res["drift_detected"]
