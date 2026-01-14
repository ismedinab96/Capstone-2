import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

import tensorflow as tf
from tensorflow import keras

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

def eval_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}

def train_sklearn(df: pd.DataFrame, target_col: str, out_dir: Path) -> dict:
    y = df[target_col].astype(float)
    X = df.drop(columns=[target_col])

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), num_cols),
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ]
    )

    candidates = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1),
        "gbr": GradientBoostingRegressor(random_state=SEED)
    }

    leaderboard = []
    trained = {}

    for name, model in candidates.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics = eval_regression(y_test, preds)
        metrics["model"] = name
        leaderboard.append(metrics)
        trained[name] = pipe

    leaderboard = sorted(leaderboard, key=lambda d: d["RMSE"])
    best_name = leaderboard[0]["model"]
    best_pipe = trained[best_name]

    out_path = out_dir / "sklearn_pipeline.joblib"
    joblib.dump(best_pipe, out_path)

    return {"best_model": best_name, "leaderboard": leaderboard, "artifact": str(out_path)}

def train_dl(df: pd.DataFrame, target_col: str, out_dir: Path) -> dict:
    y = df[target_col].astype(np.float32)
    X = df.drop(columns=[target_col]).copy()

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    # imputación simple
    for c in num_cols:
        X[c] = X[c].astype(float).fillna(X[c].median())
    for c in cat_cols:
        X[c] = X[c].astype(str)
        X[c] = X[c].replace({"nan": np.nan}).fillna(X[c].mode(dropna=True)[0])

    X_oh = pd.get_dummies(X, columns=cat_cols, drop_first=False)
    X_values = X_oh.values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(X_values, y, test_size=0.2, random_state=SEED)

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    inputs = keras.Input(shape=(X_train.shape[1],))
    x = keras.layers.Dense(256, activation="relu")(inputs)
    x = keras.layers.Dropout(0.25)(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.20)(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    outputs = keras.layers.Dense(1)(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=[keras.metrics.MeanAbsoluteError(name="mae")])

    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)]
    model.fit(X_train, y_train, validation_split=0.2, epochs=300, batch_size=32, callbacks=callbacks, verbose=1)

    preds = model.predict(X_test, verbose=0).reshape(-1)
    metrics = eval_regression(y_test, preds)

    dl_model_path = out_dir / "dl_model.keras"
    model.save(dl_model_path)

    dl_scaler_path = out_dir / "dl_scaler.joblib"
    joblib.dump(scaler, dl_scaler_path)

    dl_cols_path = out_dir / "dl_columns.json"
    dl_cols_path.write_text(json.dumps(list(X_oh.columns), indent=2), encoding="utf-8")

    return {"metrics": metrics, "artifacts": [str(dl_model_path), str(dl_scaler_path), str(dl_cols_path)]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help='Ruta al CSV (ej: data/Life Expectancy Data.csv)')
    ap.add_argument("--target", default="Life expectancy", help="Nombre columna target")
    ap.add_argument("--out", default="models", help="Directorio de salida")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    df.columns = [c.strip().replace("  ", " ") for c in df.columns]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sk = train_sklearn(df, args.target, out_dir)
    dl = train_dl(df, args.target, out_dir)

    report = {"sklearn": sk, "deep_learning": dl}
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
