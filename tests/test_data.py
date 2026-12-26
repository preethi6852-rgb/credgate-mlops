"""Data checks on the real cleaned dataset. Skipped automatically when the file is absent (e.g. in CI)."""
from pathlib import Path

import pandas as pd
import pytest

from features import CAT_COLS, NUM_COLS, TARGET

DATA = Path("data/loans_clean.parquet")
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="cleaned data not available")


@pytest.fixture(scope="module")
def loans():
    return pd.read_parquet(DATA)


def test_required_columns_exist(loans):
    assert set(NUM_COLS + CAT_COLS + [TARGET, "issue_d"]) <= set(loans.columns)


def test_target_is_binary(loans):
    assert set(loans[TARGET].unique()) <= {0, 1}


def test_default_rate_is_plausible(loans):
    assert 0.05 < loans[TARGET].mean() < 0.30


def test_no_leaky_columns(loans):
    leaky = {"total_pymnt", "recoveries", "last_pymnt_d", "out_prncp",
             "collection_recovery_fee", "int_rate", "grade", "sub_grade", "installment"}
    assert leaky.isdisjoint(loans.columns)


def test_loans_are_within_the_expected_period(loans):
    assert loans["issue_d"].min() >= pd.Timestamp("2012-01-01")
    assert loans["issue_d"].max() <= pd.Timestamp("2015-12-31")


def test_both_periods_have_enough_loans(loans):
    ref = int((loans["issue_d"] < "2014-01-01").sum())
    assert ref > 50_000
    assert len(loans) - ref > 100_000
