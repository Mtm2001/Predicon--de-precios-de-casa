"""
Entrena un modelo de predicción de precios de casas (California Housing)
y guarda los artefactos necesarios para servir predicciones desde Flask.
Se ejecuta en local o en Colab antes del despliegue.
"""

import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "model"))
os.makedirs(MODEL_DIR, exist_ok=True)


def train_model(random_state: int = 42):
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()

    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(random_state=random_state)),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics = {
        "r2": float(r2_score(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "samples": len(df),
        "features": list(X.columns),
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "model": "GradientBoostingRegressor + StandardScaler",
    }

    model_path = os.path.join(MODEL_DIR, "housing_price_predictor.pkl")
    joblib.dump(pipeline, model_path)

    metrics_path = os.path.join(MODEL_DIR, "model_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return model_path, metrics_path, metrics


if __name__ == "__main__":
    model_path, metrics_path, metrics = train_model()
    print(f"Modelo guardado en: {model_path}")
    print(f"Métricas guardadas en: {metrics_path}")
    print(f"Métricas: {json.dumps(metrics, indent=2)}")

