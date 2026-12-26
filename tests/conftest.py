import numpy as np
import pandas as pd
import pytest

from features import CAT_COLS, NUM_COLS


def _make_loans(n: int = 50, seed: int = 0) -> pd.DataFrame:
    """Small synthetic loan table with the same columns as the real data."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(50, 10, n) for c in NUM_COLS})
    df["home_ownership"] = rng.choice(["RENT", "OWN", "MORTGAGE"], n)
    df["verification_status"] = rng.choice(["Verified", "Not Verified"], n)
    df["purpose"] = rng.choice(["debt_consolidation", "credit_card"], n)
    df["addr_state"] = rng.choice(["CA", "NY", "TX"], n)
    return df


@pytest.fixture
def make_loans():
    return _make_loans
