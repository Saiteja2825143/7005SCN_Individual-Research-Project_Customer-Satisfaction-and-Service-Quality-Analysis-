
from pathlib import Path
import json
import logging

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from flask import Flask, render_template, request

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent

PREPROCESSOR_PATH = BASE_DIR / "preprocessor.joblib"
CLASSIFIER_PATH = BASE_DIR / "xgboost_classifier.json"
FEATURES_PATH = BASE_DIR / "features.txt"
METRICS_PATH = BASE_DIR / "model_metrics.json"

DATASET_CANDIDATES = [
    BASE_DIR / "Skytrax Airline Review Data (1).xlsx",
    BASE_DIR / "Skytrax Airline Review Data.xlsx",
    BASE_DIR / "Skytrax Airline Review Data (1).csv",
    BASE_DIR / "airline_reviews.csv",
]

# Check that all required model artifacts exist.
for path in [PREPROCESSOR_PATH, CLASSIFIER_PATH, FEATURES_PATH]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path.name}. "
            "Place it beside app.py."
        )

# Load preprocessing and XGBoost separately.
preprocessor = joblib.load(PREPROCESSOR_PATH)

classifier = xgb.XGBClassifier()
classifier.load_model(str(CLASSIFIER_PATH))

FEATURES = FEATURES_PATH.read_text(
    encoding="utf-8"
).splitlines()

RATING_FEATURES = [
    feature for feature in [
        "seat_comfort",
        "cabin_staff_service",
        "food__beverages",
        "inflight_entertainment",
        "ground_service",
        "wifi__connectivity",
        "value_for_money",
    ]
    if feature in FEATURES
]


def load_reviews():
    """Load the original dataset if it is present."""
    for path in DATASET_CANDIDATES:
        if path.exists():
            if path.suffix.lower() == ".csv":
                return pd.read_csv(path), path.name
            return pd.read_excel(path), path.name

    return None, None


def build_input(form):
    """Build an input row in the exact model training column order."""
    data = {}

    for feature in FEATURES:
        value = form.get(feature, "").strip()

        if feature in RATING_FEATURES:
            if value:
                rating = float(value)

                if not 1 <= rating <= 5:
                    raise ValueError(
                        f"{feature.replace('_', ' ').title()} "
                        "must be between 1 and 5."
                    )

                data[feature] = rating
            else:
                data[feature] = np.nan
        else:
            data[feature] = value if value else np.nan

    return pd.DataFrame([data], columns=FEATURES)


def transform_input(input_df):
    """Apply the fitted preprocessing pipeline."""
    transformed = preprocessor.transform(input_df)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    return transformed


def predict_row(input_df):
    """Return the prediction, probability and transformed features."""
    transformed = transform_input(input_df)

    prediction = int(classifier.predict(transformed)[0])

    probability = None

    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(transformed)[0]
        classes = list(classifier.classes_)

        if 1 in classes:
            probability = float(
                probabilities[classes.index(1)]
            )

    return transformed, prediction, probability


def experience_label(prediction):
    """Use recommendation as a proxy, not a direct satisfaction score."""
    if prediction == 1:
        return "Positive Customer Experience (likely to recommend)"

    return "Negative Customer Experience (unlikely to recommend)"


@app.route("/")
def home():
    _, dataset_name = load_reviews()

    return render_template(
        "index.html",
        dataset_available=dataset_name is not None,
        dataset_name=dataset_name,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    error = None

    form_data = (
        request.form.to_dict()
        if request.method == "POST"
        else {}
    )

    if request.method == "POST":
        try:
            input_df = build_input(request.form)
            _, prediction, probability = predict_row(input_df)

            result = {
                "label": experience_label(prediction),
                "probability": probability,
            }

        except ValueError as exc:
            error = str(exc)

        except Exception:
            app.logger.exception("Prediction failed")
            error = (
                "Prediction failed. Check the input values and "
                "review the PyCharm terminal for details."
            )

    return render_template(
        "predict.html",
        features=FEATURES,
        rating_features=RATING_FEATURES,
        form_data=form_data,
        result=result,
        error=error,
    )


@app.route("/analysis")
def analysis():
    feature_rows = []
    service_rows = []
    recommendation_summary = None
    dataset_error = None

    # Global XGBoost feature importance.
    try:
        feature_names = preprocessor.get_feature_names_out()
        importances = classifier.feature_importances_

        feature_rows = sorted(
            [
                {
                    "feature": str(name),
                    "importance": float(score),
                }
                for name, score in zip(
                    feature_names, importances
                )
            ],
            key=lambda item: item["importance"],
            reverse=True,
        )[:15]

    except Exception:
        app.logger.exception("Feature importance failed")

    # Descriptive analysis using the actual review dataset.
    reviews, dataset_name = load_reviews()

    if reviews is not None:
        try:
            for column in RATING_FEATURES:
                if column not in reviews.columns:
                    continue

                values = pd.to_numeric(
                    reviews[column], errors="coerce"
                ).dropna()

                if not values.empty:
                    service_rows.append({
                        "feature": (
                            column.replace("__", " ")
                            .replace("_", " ")
                            .title()
                        ),
                        "mean": round(float(values.mean()), 3),
                        "count": int(values.count()),
                    })

            if "recommended" in reviews.columns:
                labels = (
                    reviews["recommended"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )

                labels = labels[labels.isin(["yes", "no"])]

                total = len(labels)
                yes_count = int((labels == "yes").sum())
                no_count = int((labels == "no").sum())

                recommendation_summary = {
                    "total": total,
                    "yes": yes_count,
                    "no": no_count,
                    "yes_pct": round(
                        100 * yes_count / total, 2
                    ) if total else 0,
                    "no_pct": round(
                        100 * no_count / total, 2
                    ) if total else 0,
                }

        except Exception:
            app.logger.exception("Dataset analysis failed")
            dataset_error = (
                "The dataset was found but could not be analyzed. "
                "Check the file and column names."
            )

    return render_template(
        "analysis.html",
        features=feature_rows,
        service_rows=service_rows,
        recommendation_summary=recommendation_summary,
        dataset_name=dataset_name,
        dataset_error=dataset_error,
    )


@app.route("/explain", methods=["GET", "POST"])
def explain():
    explanation = None
    error = None

    form_data = (
        request.form.to_dict()
        if request.method == "POST"
        else {}
    )

    if request.method == "POST":
        try:
            input_df = build_input(request.form)

            transformed, prediction, probability = predict_row(
                input_df
            )

            feature_names = preprocessor.get_feature_names_out()

            transformed_df = pd.DataFrame(
                transformed,
                columns=feature_names,
            )

            explainer = shap.TreeExplainer(classifier)
            shap_result = explainer(transformed_df)

            values = np.asarray(shap_result.values)
            base_values = np.asarray(shap_result.base_values)

            # Handle common SHAP output shapes.
            if values.ndim == 3:
                class_index = 1 if values.shape[-1] > 1 else 0
                row_values = values[0, :, class_index]

                if base_values.ndim >= 2:
                    base_value = float(
                        base_values[0, class_index]
                    )
                else:
                    base_value = float(
                        base_values.reshape(-1)[-1]
                    )

            elif values.ndim == 2:
                row_values = values[0]
                base_value = float(
                    base_values.reshape(-1)[0]
                )

            else:
                raise ValueError(
                    "Unexpected SHAP output shape."
                )

            items = [
                {
                    "feature": str(name),
                    "impact": float(value),
                }
                for name, value in zip(
                    feature_names, row_values
                )
            ]

            items.sort(
                key=lambda item: abs(item["impact"]),
                reverse=True,
            )

            explanation = {
                "label": experience_label(prediction),
                "probability": probability,
                "base_value": base_value,
                "items": items[:12],
            }

        except Exception:
            app.logger.exception("SHAP explanation failed")
            error = (
                "SHAP could not calculate this explanation. "
                "Review the detailed error in the PyCharm terminal."
            )

    return render_template(
        "explain.html",
        features=FEATURES,
        rating_features=RATING_FEATURES,
        form_data=form_data,
        explanation=explanation,
        error=error,
    )


@app.route("/evaluation")
def evaluation():
    metrics = None
    error = None

    if METRICS_PATH.exists():
        try:
            metrics = json.loads(
                METRICS_PATH.read_text(encoding="utf-8")
            )
        except Exception:
            error = "The evaluation metrics file could not be read."
    else:
        error = (
            "Evaluation results have not been exported yet. "
            "Save the real held-out test metrics from Colab as "
            "model_metrics.json."
        )

    return render_template(
        "evaluation.html",
        metrics=metrics,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
