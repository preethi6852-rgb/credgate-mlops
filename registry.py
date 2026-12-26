"""Model registry helpers: compare challenger vs champion, promote, roll back.

Commands:
  python registry.py status
  python registry.py stage [--version N]     # mark a version as the challenger (default: newest)
  python registry.py evaluate [--margin 0.02]  # compare on the holdout; promote only if it wins
  python registry.py rollback
"""
import argparse
import json
import sqlite3
import time

import mlflow
import mlflow.xgboost
import pandas as pd
import requests
import xgboost as xgb
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from features import TARGET, build_features

MODEL_NAME = "loan_default"
DB_PATH = "predictions.db"
API_URL = "http://127.0.0.1:8000"
HOLDOUT_START, HOLDOUT_END = "2015-07-01", "2015-12-31"
DEFAULT_MARGIN = 0.02  # challenger must beat the champion's PR-AUC by 2% (relative)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()


def version_of(alias: str):
    try:
        return str(client.get_model_version_by_alias(MODEL_NAME, alias).version)
    except Exception:
        return None


def _load(alias: str):
    model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@{alias}")
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    return model, list(booster.feature_names)


def _score(model, cols, df):
    X = build_features(df, columns=cols)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(xgb.DMatrix(X))


def _metrics(y, p) -> dict:
    return {"auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p))}


def log_event(event: str, from_v, to_v, details: dict) -> None:
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts REAL, event TEXT, from_version TEXT, to_version TEXT, details TEXT)")
    con.execute("INSERT INTO events (ts, event, from_version, to_version, details) "
                "VALUES (?, ?, ?, ?, ?)",
                (time.time(), event, from_v, to_v, json.dumps(details)))
    con.commit()
    con.close()


def reload_api() -> None:
    try:
        r = requests.post(f"{API_URL}/reload", timeout=10)
        print("API now serving champion version:", r.json().get("champion_version"))
    except Exception:
        print("(API not reachable. Restart it, or call POST /reload later.)")


def compare() -> dict:
    """Score champion and challenger on the holdout. Changes nothing."""
    champ_v, chall_v = version_of("champion"), version_of("challenger")
    if champ_v is None:
        raise SystemExit("No champion found. Run train.py first.")
    if chall_v is None:
        raise SystemExit("No challenger found. Train one with:\n"
                         "  python train.py --start 2012-01-01 --end 2015-06-30 --alias challenger")
    if champ_v == chall_v:
        raise SystemExit("Champion and challenger are the same version.")

    df = pd.read_parquet("data/loans_clean.parquet")
    hold = df[(df.issue_d >= HOLDOUT_START) & (df.issue_d <= HOLDOUT_END)]
    y = hold[TARGET].to_numpy()

    out = {"champion_version": champ_v, "challenger_version": chall_v,
           "holdout_rows": int(len(hold)), "holdout_default_rate": float(y.mean())}
    for name in ("champion", "challenger"):
        model, cols = _load(name)
        out[name] = _metrics(y, _score(model, cols, hold))
    out["pr_auc_gain"] = out["challenger"]["pr_auc"] / out["champion"]["pr_auc"] - 1
    return out


def promote(details: dict | None = None) -> None:
    champ_v, chall_v = version_of("champion"), version_of("challenger")
    client.set_registered_model_alias(MODEL_NAME, "previous_champion", champ_v)
    client.set_registered_model_alias(MODEL_NAME, "champion", chall_v)
    try:
        client.delete_registered_model_alias(MODEL_NAME, "challenger")
    except Exception:
        pass
    log_event("promoted", champ_v, chall_v, details or {})
    print(f"PROMOTED: champion is now version {chall_v} (was {champ_v}).")
    reload_api()


def rollback() -> None:
    prev, cur = version_of("previous_champion"), version_of("champion")
    if prev is None:
        raise SystemExit("Nothing to roll back to.")
    client.set_registered_model_alias(MODEL_NAME, "champion", prev)
    client.set_registered_model_alias(MODEL_NAME, "previous_champion", cur)
    log_event("rollback", cur, prev, {})
    print(f"ROLLED BACK: champion is now version {prev} (was {cur}).")
    reload_api()


def stage(version: str | None) -> None:
    if version is None:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        version = str(max(int(v.version) for v in versions))
    client.set_registered_model_alias(MODEL_NAME, "challenger", str(version))
    print(f"Version {version} is now the challenger.")


def print_comparison(r: dict) -> None:
    print(f"\nHoldout: {r['holdout_rows']} loans issued {HOLDOUT_START} to {HOLDOUT_END} "
          f"(default rate {r['holdout_default_rate']:.3f})")
    print(f"{'':22}{'AUC':>8}{'PR-AUC':>9}{'Brier':>9}")
    for name, v in (("champion", r["champion_version"]), ("challenger", r["challenger_version"])):
        m = r[name]
        print(f"{name + ' (v' + v + ')':22}{m['auc']:8.3f}{m['pr_auc']:9.3f}{m['brier']:9.4f}")
    print(f"\nPR-AUC change: {r['pr_auc_gain']:+.1%}")


def evaluate(margin: float) -> None:
    r = compare()
    print_comparison(r)
    print(f"Promotion rule: challenger PR-AUC must be at least {margin:.0%} better")
    if r["pr_auc_gain"] >= margin:
        print("DECISION: challenger wins.")
        promote({"margin": margin, **r})
    else:
        print("DECISION: challenger rejected, champion stays.")
        log_event("rejected", r["champion_version"], r["challenger_version"],
                  {"margin": margin, **r})


def status() -> None:
    print("champion          :", version_of("champion"))
    print("challenger        :", version_of("challenger"))
    print("previous_champion :", version_of("previous_champion"))
    con = sqlite3.connect(DB_PATH)
    try:
        ev = pd.read_sql_query("SELECT ts, event, from_version, to_version FROM events "
                               "ORDER BY id DESC LIMIT 5", con)
        if not ev.empty:
            ev["ts"] = pd.to_datetime(ev["ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
            print("\nRecent events:\n" + ev.to_string(index=False))
    except Exception:
        pass
    finally:
        con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("rollback")
    s = sub.add_parser("stage")
    s.add_argument("--version")
    e = sub.add_parser("evaluate")
    e.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    a = ap.parse_args()
    if a.cmd == "status":
        status()
    elif a.cmd == "rollback":
        rollback()
    elif a.cmd == "stage":
        stage(a.version)
    elif a.cmd == "evaluate":
        evaluate(a.margin)
