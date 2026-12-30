"""Export one registered model to small files that the public version can load without MLflow."""
import json
import os

import mlflow
import mlflow.xgboost

VERSION = "3"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.xgboost.load_model(f"models:/loan_default/{VERSION}")
booster = model.get_booster() if hasattr(model, "get_booster") else model

os.makedirs("public", exist_ok=True)
booster.save_model("public/model.json")
with open("public/model_info.json", "w", encoding="utf-8") as f:
    json.dump({"version": VERSION, "columns": list(booster.feature_names)}, f, indent=2)

size = os.path.getsize("public/model.json") / 1e6
print(f"Exported model v{VERSION}: public/model.json ({size:.1f} MB)")