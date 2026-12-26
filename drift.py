"""Drift check: compare logged prediction inputs against the training data (2012-13).

Uses PSI (Population Stability Index), a standard credit-risk monitoring metric:
  PSI < 0.1 stable | 0.1-0.2 small shift | >= 0.2 significant shift

Usage:
  python drift.py --batch shock       # a replayed batch
  python drift.py --last 300          # the most recent 300 logged predictions
"""
import argparse
import json
import sqlite3

import numpy as np
import pandas as pd

from features import NUM_COLS, CAT_COLS

DB_PATH = "predictions.db"
PSI_THRESHOLD = 0.2     # a feature counts as drifted at or above this
SHARE_THRESHOLD = 0.2   # overall drift if at least this share of features drifted
FEATURES = NUM_COLS + CAT_COLS

_REF = None


def load_reference() -> pd.DataFrame:
    global _REF
    if _REF is None:
        df = pd.read_parquet("data/loans_clean.parquet")
        _REF = df[df.issue_d < "2014-01-01"][FEATURES]
    return _REF


def load_logged(batch: str | None = None, last: int | None = None) -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    try:
        if batch:
            q = ("SELECT p.id, p.ts, p.model_version, p.score, p.inputs "
                 "FROM predictions p JOIN outcomes o ON o.prediction_id = p.id "
                 "WHERE o.batch = ? ORDER BY p.id")
            rows = pd.read_sql_query(q, con, params=(batch,))
        else:
            rows = pd.read_sql_query(
                "SELECT id, ts, model_version, score, inputs FROM predictions ORDER BY id", con)
            if last:
                rows = rows.tail(last)
    finally:
        con.close()
    if rows.empty:
        return rows
    inputs = pd.json_normalize(rows["inputs"].map(json.loads).tolist())
    return pd.concat([rows.drop(columns="inputs").reset_index(drop=True), inputs], axis=1)


def _psi(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    r = np.clip(ref_counts / ref_counts.sum(), 1e-4, None)
    c = np.clip(cur_counts / cur_counts.sum(), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref = ref.dropna().to_numpy(float)
    cur = cur.dropna().to_numpy(float)
    if len(cur) == 0:
        return 0.0
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])
    size = len(inner) + 1
    ref_counts = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=size)
    cur_counts = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=size)
    return _psi(ref_counts.astype(float), cur_counts.astype(float))


def _psi_categorical(ref: pd.Series, cur: pd.Series, top_k: int = 8) -> float:
    top = [str(x) for x in ref.astype(str).value_counts().head(top_k).index]
    cats = top + ["other"]

    def counts(s: pd.Series) -> np.ndarray:
        s = s.astype(str)
        s = s.where(s.isin(top), "other")
        return s.value_counts().reindex(cats, fill_value=0).to_numpy(float)

    return _psi(counts(ref), counts(cur))


def check_drift(current: pd.DataFrame) -> dict:
    ref = load_reference()
    rows = []
    for col in FEATURES:
        if col in NUM_COLS:
            value, kind = _psi_numeric(ref[col], current[col]), "numeric"
        else:
            value, kind = _psi_categorical(ref[col], current[col]), "categorical"
        rows.append({"feature": col, "type": kind, "psi": round(value, 3),
                     "drifted": bool(value >= PSI_THRESHOLD)})
    table = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    n = int(table.drifted.sum())
    share = n / len(table)
    return {"table": table, "n_drifted": n, "share": share,
            "drift_detected": share >= SHARE_THRESHOLD, "n_rows": len(current)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch")
    ap.add_argument("--last", type=int)
    a = ap.parse_args()
    try:
        cur = load_logged(a.batch, a.last)
    except Exception as e:
        raise SystemExit(f"Could not read logged predictions: {e}\n"
                         "Run replay_traffic.py first.")
    if cur.empty:
        raise SystemExit("No logged predictions found for that selection.")
    res = check_drift(cur)
    print(res["table"].to_string(index=False))
    print(f"\nRows checked: {res['n_rows']} | drifted features: "
          f"{res['n_drifted']}/{len(res['table'])} ({res['share']:.0%})")
    print("DECISION:", "DRIFT DETECTED -> retrain" if res["drift_detected"]
          else "No significant drift")
