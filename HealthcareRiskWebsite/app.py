
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request
from sklearn.preprocessing import OneHotEncoder

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "healthcare_patient_risk_model.pkl"

# Load the complete fitted pipeline: preprocessing + Logistic Regression
model = joblib.load(MODEL_PATH)

# Read the preprocessing steps saved inside the pipeline
preprocessor = model.named_steps["preprocessor"]

numeric_columns = []
categorical_columns = []
category_options = {}

for name, transformer, columns in preprocessor.transformers_:
    if name == "remainder" or transformer == "drop":
        continue

    columns = list(columns)

    if name == "num":
        numeric_columns = columns

    elif name == "cat":
        categorical_columns = columns

        # Find the fitted OneHotEncoder in the categorical pipeline
        encoder = next(
            step for step in transformer.named_steps.values()
            if isinstance(step, OneHotEncoder)
        )

        # Use categories learned from the training data
        for column, categories in zip(
            categorical_columns, encoder.categories_
        ):
            category_options[column] = [
                str(value) for value in categories
            ]

# Preserve the feature order used during training
if hasattr(model, "feature_names_in_"):
    feature_columns = list(model.feature_names_in_)
else:
    feature_columns = numeric_columns + categorical_columns


def make_label(column):
    """Convert column_name into a readable form label."""
    return column.replace("_", " ")


@app.route("/", methods=["GET", "POST"])
def index():
    fields = []

    for column in feature_columns:
        if column in numeric_columns:
            fields.append({
                "name": column,
                "label": make_label(column),
                "type": "number",
                "options": []
            })
        else:
            fields.append({
                "name": column,
                "label": make_label(column),
                "type": "select",
                "options": category_options.get(column, [])
            })

    result = None
    error = None

    if request.method == "POST":
        try:
            patient_data = {}

            for column in feature_columns:
                value = request.form.get(column, "").strip()

                if value == "":
                    raise ValueError(
                        f"Please provide a value for {make_label(column)}."
                    )

                if column in numeric_columns:
                    patient_data[column] = float(value)
                else:
                    # Reject categories not seen during training
                    allowed = category_options.get(column, [])
                    if value not in allowed:
                        raise ValueError(
                            f"Invalid option for {make_label(column)}."
                        )
                    patient_data[column] = value

            # DataFrame columns and order must match model training
            patient_df = pd.DataFrame(
                [patient_data], columns=feature_columns
            )

            prediction = int(model.predict(patient_df)[0])
            probabilities = model.predict_proba(patient_df)[0]

            classes = list(model.named_steps["model"].classes_)
            high_risk_index = classes.index(1)

            high_risk_probability = float(
                probabilities[high_risk_index]
            )

            result = {
                "label": "High Risk" if prediction == 1 else "Low Risk",
                "prediction": prediction,
                "high_probability": round(
                    high_risk_probability * 100, 2
                ),
                "low_probability": round(
                    (1 - high_risk_probability) * 100, 2
                )
            }

        except (ValueError, TypeError, KeyError, StopIteration) as exc:
            error = str(exc) or (
                "The prediction could not be completed. "
                "Check the model and input fields."
            )

    return render_template(
        "index.html",
        fields=fields,
        result=result,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
