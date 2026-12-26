"""Train XGBoost on a time window, log to MLflow, register, and set an alias.

First model:   python train.py                      (2012-2013, alias=champion)
Retrain later: python train.py --start 2013-01-01 --end 2014-12-31 --alias challenger
"""
import argparse
import pandas as pd
import mlflow
import mlflow.xgboost
from mlflow.tracking import MlflowClient
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

from features import build_features, TARGET

MODEL_NAME = "loan_default"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CredGate")


def main(start: str, end: str, alias: str):
    df = pd.read_parquet("data/loans_clean.parquet")
    df = df[(df.issue_d >= start) & (df.issue_d <= end)].sort_values("issue_d")

    # time-based split: oldest 80% train, newest 20% validation
    cut = int(len(df) * 0.8)
    train_df, val_df = df.iloc[:cut], df.iloc[cut:]

    X_train = build_features(train_df)
    cols = list(X_train.columns)
    X_val = build_features(val_df, columns=cols)
    y_train, y_val = train_df[TARGET], val_df[TARGET]

    params = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", eval_metric="auc", random_state=42)

    with mlflow.start_run(run_name=f"train_{start}_{end}"):
        model = XGBClassifier(**params).fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, proba)
        pr_auc = average_precision_score(y_val, proba)

        mlflow.log_params({**params, "train_start": start, "train_end": end,
                           "n_train": len(train_df), "n_val": len(val_df)})
        mlflow.log_metrics({"val_auc": auc, "val_pr_auc": pr_auc,
                            "val_default_rate": float(y_val.mean())})
        mlflow.log_dict({"columns": cols}, "columns.json")
        mlflow.xgboost.log_model(model, artifact_path="model",
                                 registered_model_name=MODEL_NAME)

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    latest = max(int(v.version) for v in versions)
    client.set_registered_model_alias(MODEL_NAME, alias, str(latest))

    print(f"Registered {MODEL_NAME} v{latest} as '{alias}' | "
          f"AUC={auc:.3f} PR-AUC={pr_auc:.3f} "
          f"(baseline PR-AUC = default rate = {y_val.mean():.3f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2012-01-01")
    p.add_argument("--end", default="2013-12-31")
    p.add_argument("--alias", default="champion")
    a = p.parse_args()
    main(a.start, a.end, a.alias)
