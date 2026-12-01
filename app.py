from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

from gaussian_naive_bayes import (
    FEATURE_NAMES,
    LABEL_MAP,
    load_and_train,
    predict_banknote,
)

app = Flask(__name__)

# Train model once when the Flask app starts
CSV_PATH = Path(__file__).parent / "banknote_authentication.csv"
TRAINING_BUNDLE = load_and_train(CSV_PATH)
MODEL = TRAINING_BUNDLE["model"]
METRICS = TRAINING_BUNDLE["metrics"]
DATASET_INFO = TRAINING_BUNDLE["dataset_info"]


@app.route("/", methods=["GET", "POST"])
def home():
    """Home page with an interactive form to test real vs. fake banknote predictions."""
    prediction_result = None
    error_message = None
    form_values = {name: "" for name in FEATURE_NAMES}

    if request.method == "POST":
        try:
            for name in FEATURE_NAMES:
                raw_val = request.form.get(name, "").strip()
                form_values[name] = raw_val
                if raw_val == "":
                    raise ValueError(f"Missing value for '{name}'.")

            prediction_result = predict_banknote(
                MODEL,
                variance=float(form_values["variance"]),
                skewness=float(form_values["skewness"]),
                curtosis=float(form_values["curtosis"]),
                entropy=float(form_values["entropy"]),
            )
        except ValueError as exc:
            error_message = f"Invalid input: {exc}"

    return render_template(
        "index.html",
        feature_names=FEATURE_NAMES,
        form_values=form_values,
        result=prediction_result,
        error=error_message,
        metrics=METRICS,
        dataset_info=DATASET_INFO,
    )


@app.route("/health", methods=["GET"])
def health():
    """Health-check endpoint to verify the API and trained model are ready."""
    return jsonify(
        {
            "status": "ok",
            "model": "GaussianNaiveBayes (from scratch)",
            "features": FEATURE_NAMES,
            "dataset": DATASET_INFO,
            "test_accuracy": METRICS["accuracy"],
        }
    )


@app.route("/model-info", methods=["GET"])
def model_info():
    """Expose learned Gaussian parameters (means, variances, priors, eps) and test metrics."""
    return jsonify(
        {
            "features": FEATURE_NAMES,
            "classes": MODEL.classes.tolist(),
            "label_map": {str(k): v for k, v in LABEL_MAP.items()},
            "eps": MODEL.eps,
            "priors": np.round(MODEL.priors, 6).tolist(),
            "means": np.round(MODEL.means, 6).tolist(),
            "variances": np.round(MODEL.variances, 6).tolist(),
            "test_metrics": METRICS,
        }
    )


@app.route("/predict", methods=["POST"])
def predict_api():
    """
    REST API endpoint for banknote prediction.

    Single sample JSON:
        {"variance": 3.6216, "skewness": 8.6661, "curtosis": -2.8073, "entropy": -0.44699}

    Batch samples JSON:
        {"samples": [[3.6216, 8.6661, -2.8073, -0.44699], [-2.5526, -7.3625, 6.9259, -0.66811]]}
    """
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be valid JSON."}), 400

    # Batch prediction mode
    if "samples" in payload:
        samples = payload["samples"]
        if not isinstance(samples, list) or len(samples) == 0:
            return jsonify({"error": "'samples' must be a non-empty list of [v, s, c, e] rows."}), 400

        try:
            X_batch = np.asarray(samples, dtype=float)
            if X_batch.ndim != 2 or X_batch.shape[1] != len(FEATURE_NAMES):
                return (
                    jsonify(
                        {
                            "error": f"Each sample must have exactly {len(FEATURE_NAMES)} numbers: {FEATURE_NAMES}."
                        }
                    ),
                    400,
                )
        except (TypeError, ValueError) as exc:
            return jsonify({"error": f"Could not parse 'samples' as floats: {exc}"}), 400

        preds = MODEL.predict(X_batch)
        probs = MODEL.predict_proba(X_batch)
        return jsonify(
            {
                "predictions": preds,
                "labels": [LABEL_MAP.get(p, str(p)) for p in preds],
                "probabilities": np.round(probs, 4).tolist(),
            }
        )

    # Single sample prediction mode
    missing = [f for f in FEATURE_NAMES if f not in payload]
    if missing:
        return (
            jsonify(
                {
                    "error": f"Missing required feature(s): {missing}",
                    "expected_fields": FEATURE_NAMES,
                }
            ),
            400,
        )

    try:
        result = predict_banknote(
            MODEL,
            variance=float(payload["variance"]),
            skewness=float(payload["skewness"]),
            curtosis=float(payload["curtosis"]),
            entropy=float(payload["entropy"]),
        )
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"All feature values must be numeric: {exc}"}), 400

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
