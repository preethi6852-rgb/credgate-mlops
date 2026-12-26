"""CredGate prediction service.

Run from the project folder:   uvicorn app:app --port 8000
Docs / test page:              http://127.0.0.1:8000/docs
"""
import json
import sqlite3
import time
from contextlib import asynccontextmanager

import mlflow
import mlflow.xgboost
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict

from features import CAT_COLS, build_features

MODEL_NAME = "loan_default"
DB_PATH = "predictions.db"
mlflow.set_tracking_uri("sqlite:///mlflow.db")

STATE: dict = {}  # holds the loaded champion model, its columns, and its version


def load_champion() -> None:
    """Load whichever model currently has the 'champion' alias."""
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@champion")
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    STATE.update(model=model, columns=list(booster.feature_names), version=str(mv.version))


def init_db() -> None:
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS predictions ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "ts REAL, model_version TEXT, score REAL, inputs TEXT)"
    )
    con.commit()
    con.close()


def log_prediction(version: str, score: float, inputs: dict) -> None:
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO predictions (ts, model_version, score, inputs) VALUES (?, ?, ?, ?)",
        (time.time(), version, score, json.dumps(inputs)),
    )
    con.commit()
    con.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    load_champion()
    yield


app = FastAPI(title="CredGate", lifespan=lifespan)


class LoanApplication(BaseModel):
    loan_amnt: float
    emp_length: float
    annual_inc: float
    dti: float
    delinq_2yrs: float
    fico: float
    open_acc: float
    pub_rec: float
    revol_bal: float
    revol_util: float
    total_acc: float
    home_ownership: str
    verification_status: str
    purpose: str
    addr_state: str

    model_config = ConfigDict(json_schema_extra={"example": {
        "loan_amnt": 10000, "emp_length": 5, "annual_inc": 60000, "dti": 15.0,
        "delinq_2yrs": 0, "fico": 690, "open_acc": 8, "pub_rec": 0,
        "revol_bal": 12000, "revol_util": 45.0, "total_acc": 20,
        "home_ownership": "RENT", "verification_status": "Verified",
        "purpose": "debt_consolidation", "addr_state": "CA",
    }})


def explain_prediction(model, X: pd.DataFrame, inputs: dict, top: int = 3) -> dict:
    """Which inputs pushed this score up or down (TreeSHAP values from XGBoost)."""
    try:
        booster = model.get_booster() if hasattr(model, "get_booster") else model
        contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
        grouped: dict[str, float] = {}
        for name, c in zip(X.columns, contribs):
            base = next((col for col in CAT_COLS if name.startswith(col + "_")), name)
            grouped[base] = grouped.get(base, 0.0) + float(c)
        total = sum(abs(v) for v in grouped.values()) or 1.0

        def item(feature: str, c: float) -> dict:
            return {"feature": feature, "value": inputs.get(feature),
                    "influence": round(abs(c) / total, 3)}

        ups = sorted(((f, c) for f, c in grouped.items() if c > 0),
                     key=lambda kv: kv[1], reverse=True)[:top]
        downs = sorted(((f, c) for f, c in grouped.items() if c < 0),
                       key=lambda kv: kv[1])[:top]
        return {"raises_risk": [item(f, c) for f, c in ups],
                "lowers_risk": [item(f, c) for f, c in downs]}
    except Exception:
        return {"raises_risk": [], "lowers_risk": []}


@app.get("/health")
def health():
    return {"status": "ok", "champion_version": STATE.get("version")}


@app.post("/predict")
def predict(application: LoanApplication):
    inputs = application.model_dump()
    X = build_features(pd.DataFrame([inputs]), columns=STATE["columns"])
    model = STATE["model"]
    if hasattr(model, "predict_proba"):
        score = float(model.predict_proba(X)[0, 1])
    else:
        score = float(model.predict(xgb.DMatrix(X))[0])
    log_prediction(STATE["version"], score, inputs)
    return {"default_risk": round(score, 4), "model_version": STATE["version"],
            "reasons": explain_prediction(model, X, inputs)}


@app.post("/reload")
def reload_champion():
    """Call this after a promotion or rollback so the API picks up the new champion."""
    load_champion()
    return {"status": "reloaded", "champion_version": STATE["version"]}