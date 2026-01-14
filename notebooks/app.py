import json
import numpy as np
import pandas as pd
from pathlib import Path
from flask import Flask, request, jsonify

import joblib

# TensorFlow es opcional si usas solo sklearn, pero aquí soportamos ambos.
import tensorflow as tf
from tensorflow import keras


ARTIFACT_DIR = Path("models")

# --- Carga artefactos sklearn ---
SK_MODEL_PATH = ARTIFACT_DIR / "sklearn_pipeline.joblib"
sk_model = joblib.load(SK_MODEL_PATH)

# --- Carga artefactos DL ---
DL_MODEL_PATH = ARTIFACT_DIR / "dl_model.keras"
DL_SCALER_PATH = ARTIFACT_DIR / "dl_scaler.joblib"
DL_COLS_PATH = ARTIFACT_DIR / "dl_columns.json"

dl_model = keras.models.load_model(DL_MODEL_PATH)
dl_scaler = joblib.load(DL_SCALER_PATH)
dl_columns = json.loads(DL_COLS_PATH.read_text(encoding="utf-8"))

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


def predict_sklearn(features: dict) -> float:
    # El pipeline hace todo: imputación + onehot + escalado + modelo
    df = pd.DataFrame([features])
    pred = float(sk_model.predict(df)[0])
    return pred


def predict_dl(features: dict) -> float:
    # Replicamos el mismo preproceso del notebook DL:
    # - imputación simple
    # - get_dummies
    # - reindex a columnas conocidas
    # - scaler
    df = pd.DataFrame([features])

    # Asegura que columnas categóricas sean string para dummies
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str)

    df_oh = pd.get_dummies(df, drop_first=False)
    df_oh = df_oh.reindex(columns=dl_columns, fill_value=0)

    X = df_oh.values.astype(np.float32)
    X = dl_scaler.transform(X)

    pred = float(dl_model.predict(X, verbose=0).reshape(-1)[0])
    return pred


@app.post("/predict")
def predict():
    payload = request.get_json(force=True)
    model_type = payload.get("model_type", "sklearn").lower()
    features = payload.get("features", {})

    if not isinstance(features, dict) or len(features) == 0:
        return jsonify({"error": "features debe ser un objeto JSON con columnas/valores"}), 400

    try:
        if model_type == "sklearn":
            yhat = predict_sklearn(features)
        elif model_type in ("dl", "keras", "deep"):
            yhat = predict_dl(features)
        else:
            return jsonify({"error": "model_type inválido. Usa: sklearn | dl"}), 400

        return jsonify({"prediction_life_expectancy": yhat, "model_type": model_type})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Para desarrollo local
    app.run(host="0.0.0.0", port=5000, debug=True)
