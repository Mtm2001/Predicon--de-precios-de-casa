import json
import os
from typing import Any, Dict

import joblib
from flask import Flask, jsonify, request


MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "model"))
MODEL_PATH = os.path.join(MODEL_DIR, "housing_price_predictor.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")

app = Flask(__name__)


def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No se encontró el modelo en {MODEL_PATH}. "
            "Ejecuta backend/train_and_save.py o exporta los artefactos desde el notebook."
        )

    model = joblib.load(MODEL_PATH)
    metrics: Dict[str, Any] = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    expected_features = list(getattr(model, "feature_names_in_", []))
    return model, metrics, expected_features


MODEL, METRICS, FEATURE_NAMES = load_artifacts()


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL is not None, "metrics": METRICS})


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    if "data" not in payload:
        return (
            jsonify(
                {
                    "error": "Debes enviar un JSON con la llave 'data'.",
                    "expected_features": FEATURE_NAMES,
                    "example": {"data": [{f: 0 for f in FEATURE_NAMES}]},
                }
            ),
            400,
        )

    rows = payload["data"]
    if not isinstance(rows, list) or len(rows) == 0:
        return jsonify({"error": "'data' debe ser una lista con al menos un elemento."}), 400

    try:
        import pandas as pd

        df = pd.DataFrame(rows)
        missing = [f for f in FEATURE_NAMES if f not in df.columns]
        if missing:
            return jsonify({"error": f"Faltan columnas: {missing}", "expected_features": FEATURE_NAMES}), 400

        df = df[FEATURE_NAMES]
        preds = MODEL.predict(df)
        return jsonify({"predictions": preds.tolist(), "units": "100k USD (MedHouseVal)"})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))

