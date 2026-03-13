from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request


APP_ROOT = Path(__file__).parent
MODEL_PATH = APP_ROOT / "models" / "model.pkl"
METRICS_PATH = APP_ROOT / "models" / "metrics.json"

FEATURES = [
    "Time",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
    "V7",
    "V8",
    "V9",
    "V10",
    "V11",
    "V12",
    "V13",
    "V14",
    "V15",
    "V16",
    "V17",
    "V18",
    "V19",
    "V20",
    "V21",
    "V22",
    "V23",
    "V24",
    "V25",
    "V26",
    "V27",
    "V28",
    "Amount",
]


def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def load_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text())


def parse_single_row(raw: str) -> Tuple[np.ndarray, List[str]]:
    errors = []
    values = [v.strip() for v in raw.split(",") if v.strip() != ""]
    if len(values) != len(FEATURES):
        errors.append(
            f"Expected {len(FEATURES)} values, got {len(values)}. "
            "Check the input order."
        )
        return np.empty((0, len(FEATURES))), errors
    try:
        row = np.array([float(v) for v in values], dtype=float).reshape(1, -1)
    except ValueError:
        errors.append("All values must be numeric.")
        return np.empty((0, len(FEATURES))), errors
    return row, errors


def parse_csv_file(file_storage) -> Tuple[pd.DataFrame, List[str]]:
    errors = []
    try:
        df = pd.read_csv(file_storage)
    except Exception:
        errors.append("Could not read the uploaded CSV file.")
        return pd.DataFrame(), errors
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {', '.join(missing)}")
        return pd.DataFrame(), errors
    return df[FEATURES], errors


app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        model_ready=MODEL_PATH.exists(),
        metrics=load_metrics(),
        features=FEATURES,
    )


@app.route("/predict", methods=["POST"])
def predict():
    model = load_model()
    if model is None:
        return render_template(
            "index.html",
            model_ready=False,
            metrics=load_metrics(),
            features=FEATURES,
            error="Model not found. Run `python train.py` first.",
        )

    errors = []
    results = []

    row_input = request.form.get("row_input", "").strip()
    file_input = request.files.get("file_input")

    if row_input:
        row, row_errors = parse_single_row(row_input)
        errors.extend(row_errors)
        if row_errors:
            return render_template(
                "index.html",
                model_ready=True,
                metrics=load_metrics(),
                features=FEATURES,
                error=" ".join(errors),
                row_input=row_input,
            )
        prob = float(model.predict_proba(row)[0, 1])
        pred = int(prob >= 0.5)
        results.append(
            {
                "index": 1,
                "probability": prob,
                "prediction": "Fraud" if pred == 1 else "Normal",
            }
        )

    if file_input and file_input.filename:
        df, file_errors = parse_csv_file(file_input)
        errors.extend(file_errors)
        if file_errors:
            return render_template(
                "index.html",
                model_ready=True,
                metrics=load_metrics(),
                features=FEATURES,
                error=" ".join(errors),
                row_input=row_input,
            )
        probs = model.predict_proba(df)[:, 1]
        preds = (probs >= 0.5).astype(int)
        for idx, (prob, pred) in enumerate(zip(probs, preds), start=1):
            results.append(
                {
                    "index": idx,
                    "probability": float(prob),
                    "prediction": "Fraud" if pred == 1 else "Normal",
                }
            )

    if not row_input and (not file_input or not file_input.filename):
        errors.append("Provide a CSV row or upload a CSV file.")

    return render_template(
        "index.html",
        model_ready=True,
        metrics=load_metrics(),
        features=FEATURES,
        error=" ".join(errors) if errors else None,
        results=results,
        row_input=row_input,
    )


if __name__ == "__main__":
    app.run(debug=True)