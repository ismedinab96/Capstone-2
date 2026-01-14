import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from tensorflow import keras

def predict_sklearn(model_path: Path, features: dict) -> float:
    model = joblib.load(model_path)
    df = pd.DataFrame([features])
    return float(model.predict(df)[0])

def predict_dl(artifact_dir: Path, features: dict) -> float:
    dl_model = keras.models.load_model(artifact_dir / "dl_model.keras")
    dl_scaler = joblib.load(artifact_dir / "dl_scaler.joblib")
    dl_columns = json.loads((artifact_dir / "dl_columns.json").read_text(encoding="utf-8"))

    df = pd.DataFrame([features])
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str)

    df_oh = pd.get_dummies(df, drop_first=False)
    df_oh = df_oh.reindex(columns=dl_columns, fill_value=0)

    X = df_oh.values.astype(np.float32)
    X = dl_scaler.transform(X)

    return float(dl_model.predict(X, verbose=0).reshape(-1)[0])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=["sklearn", "dl"], default="sklearn")
    ap.add_argument("--models", default="models", help="Directorio models/")
    ap.add_argument("--features", required=True, help="JSON string o ruta a .json")
    args = ap.parse_args()

    feat_arg = args.features
    if Path(feat_arg).exists():
        raw = json.loads(Path(feat_arg).read_text(encoding="utf-8"))
        features = raw["features"] if isinstance(raw, dict) and "features" in raw else raw
    else:
        features = json.loads(feat_arg)

    models_dir = Path(args.models)

    if args.model_type == "sklearn":
        pred = predict_sklearn(models_dir / "sklearn_pipeline.joblib", features)
    else:
        pred = predict_dl(models_dir, features)

    print(json.dumps({"prediction_life_expectancy": pred, "model_type": args.model_type}, indent=2))

if __name__ == "__main__":
    main()
