"""Calibration check: when the model says X% risk, do about X% of those loans default?

Usage:   python calibration_check.py [--alias champion]
Output:  a table in the terminal, and calibration_<alias>.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from features import TARGET
from registry import HOLDOUT_END, HOLDOUT_START, _load, _score, version_of

ap = argparse.ArgumentParser()
ap.add_argument("--alias", default="champion")
args = ap.parse_args()

v = version_of(args.alias)
if v is None:
    raise SystemExit(f"No model with alias '{args.alias}'.")

df = pd.read_parquet("data/loans_clean.parquet")
hold = df[(df.issue_d >= HOLDOUT_START) & (df.issue_d <= HOLDOUT_END)]
y = hold[TARGET].to_numpy()
model, cols = _load(args.alias)
p = _score(model, cols, hold)


def calib_table(bins: int) -> pd.DataFrame:
    d = pd.DataFrame({"p": p, "y": y})
    d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
    t = (d.groupby("bin", observed=True)
           .agg(loans=("y", "size"), avg_predicted=("p", "mean"), actual_rate=("y", "mean"))
           .reset_index(drop=True))
    t["gap"] = t["avg_predicted"] - t["actual_rate"]
    return t


deciles = calib_table(10)
ece = float((deciles["loans"] * deciles["gap"].abs()).sum() / deciles["loans"].sum())

print(f"\nModel: {args.alias} (v{v}) | holdout: {len(y):,} loans, {HOLDOUT_START} to {HOLDOUT_END}")
print(f"Average predicted risk : {p.mean():.3f}")
print(f"Actual default rate    : {y.mean():.3f}")
print(f"Brier score            : {brier_score_loss(y, p):.4f}")
print(f"Calibration error (ECE): {ece:.4f}   (average gap between predicted and actual)\n")
print("Loans grouped from safest to riskiest tenth (gap = predicted minus actual):")
print(deciles.round(3).to_string(index=False))

order = np.argsort(p)
k = max(1, int(0.05 * len(p)))
low, high = order[:k], order[-k:]
print(f"\nSafest 5% of applicants : predicted {p[low].mean():.3f} | actual {y[low].mean():.3f}")
print(f"Riskiest 5%             : predicted {p[high].mean():.3f} | actual {y[high].mean():.3f}")

fine = calib_table(20)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
top = float(max(fine["avg_predicted"].max(), fine["actual_rate"].max())) * 1.1
ax.plot([0, top], [0, top], "--", color="grey", label="perfectly calibrated")
ax.plot(fine["avg_predicted"], fine["actual_rate"], "o-", color="#4c9be8", label=f"{args.alias} v{v}")
ax.set_xlabel("Average predicted default risk")
ax.set_ylabel("Actual default rate")
ax.set_title("Calibration on unseen 2015 loans")
ax.legend()
fig.tight_layout()
out = f"calibration_{args.alias}.png"
fig.savefig(out, dpi=150)
print(f"\nSaved plot: {out}")
