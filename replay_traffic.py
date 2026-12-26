"""Replay real loans through the API so there is traffic to monitor.

Batches:
  healthy : loans from late 2013 (look like the training data)
  drifted : loans from 2015 (the real "future" borrowers)
  shock   : late-2013 loans with an injected shift (guaranteed drift for demos)

Usage (API must be running; don't use the website while this runs):
  python replay_traffic.py --batch healthy --n 500
"""
import argparse
import sqlite3

import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from features import NUM_COLS, CAT_COLS, TARGET

API_URL = "http://127.0.0.1:8000"
DB_PATH = "predictions.db"

p = argparse.ArgumentParser()
p.add_argument("--batch", required=True, choices=["healthy", "drifted", "shock"])
p.add_argument("--n", type=int, default=500)
args = p.parse_args()

df = pd.read_parquet("data/loans_clean.parquet")
medians = df[NUM_COLS].median()

if args.batch in ("healthy", "shock"):
    pool = df[(df.issue_d >= "2013-09-01") & (df.issue_d <= "2013-12-31")]
else:
    pool = df[df.issue_d >= "2015-01-01"]

sample = pool.sample(args.n).copy()
sample[NUM_COLS] = sample[NUM_COLS].fillna(medians)
for c in CAT_COLS:
    sample[c] = sample[c].fillna("OTHER").astype(str)

if args.batch == "shock":
    sample["annual_inc"] = sample["annual_inc"] * 0.6
    sample["dti"] = (sample["dti"] + 10).clip(upper=60)
    sample["loan_amnt"] = (sample["loan_amnt"] * 1.5).clip(upper=40000)
    sample["revol_util"] = (sample["revol_util"] + 20).clip(upper=100)

# remember where the id counter is, so we can link outcomes to predictions
con = sqlite3.connect(DB_PATH)
con.execute("CREATE TABLE IF NOT EXISTS outcomes ("
            "prediction_id INTEGER PRIMARY KEY, actual_default INTEGER, batch TEXT)")
con.commit()
start_id = con.execute("SELECT COALESCE(MAX(id), 0) FROM predictions").fetchone()[0]
con.close()

scores, ok = [], 0
session = requests.Session()
records = sample[NUM_COLS + CAT_COLS].to_dict("records")
for i, rec in enumerate(records, 1):
    payload = {k: (float(v) if k in NUM_COLS else str(v)) for k, v in rec.items()}
    r = session.post(f"{API_URL}/predict", json=payload, timeout=10)
    if r.ok:
        ok += 1
        scores.append(r.json()["default_risk"])
    if i % 100 == 0:
        print(f"  sent {i}/{len(records)}")

if ok != len(records):
    raise SystemExit(f"Only {ok}/{len(records)} requests succeeded. Outcomes NOT saved; "
                     "check the API terminal for errors and run again.")

# "reveal" the true outcomes later, like real loans do (delayed labels)
actual = sample[TARGET].tolist()
con = sqlite3.connect(DB_PATH)
con.executemany("INSERT OR REPLACE INTO outcomes VALUES (?, ?, ?)",
                [(start_id + 1 + i, int(y), args.batch) for i, y in enumerate(actual)])
con.commit()
con.close()

print(f"\nBatch '{args.batch}': {ok} loans scored")
print(f"  average predicted risk : {sum(scores) / len(scores):.3f}")
print(f"  actual default rate    : {sum(actual) / len(actual):.3f}")
if 0 < sum(actual) < len(actual):
    print(f"  AUC on this batch      : {roc_auc_score(actual, scores):.3f}")
