"""ONE feature function used by training AND serving (prevents training/serving skew)."""
import pandas as pd

TARGET = "default"
NUM_COLS = ["loan_amnt", "emp_length", "annual_inc", "dti", "delinq_2yrs",
            "fico", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc"]
CAT_COLS = ["home_ownership", "verification_status", "purpose", "addr_state"]


def build_features(df: pd.DataFrame, columns: list | None = None) -> pd.DataFrame:
    """Turn raw loan rows into model inputs.

    Training: call with columns=None, then save X.columns.
    Serving:  pass the saved column list so the layout matches exactly.
    """
    X = pd.get_dummies(df[NUM_COLS + CAT_COLS], columns=CAT_COLS, dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X
