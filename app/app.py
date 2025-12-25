from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Paths
MODELS_PATH = "../models"
FEATURES_PATH = "../models/feature_columns.pkl"

# Load feature columns used during training
FEATURE_COLUMNS = joblib.load(FEATURES_PATH)

# Available models
MODEL_NAMES = {
    "Logistic Regression": "logistic_model.pkl",
    "Random Forest": "rf_model.pkl",
    "Gradient Boosting": "gb_model.pkl"
}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    input_values = {}

    if request.method == "POST":
        # Collect raw input
        raw_input = {}
        for feature in FEATURE_COLUMNS:
            value = request.form.get(feature)
            input_values[feature] = value if value else ""
            try:
                raw_input[feature] = float(value) if value else 0
            except ValueError:
                raw_input[feature] = value

        # Convert to DataFrame
        df_input = pd.DataFrame([raw_input])

        # One-hot encode
        df_input = pd.get_dummies(df_input)

        # 🔑 ALIGN FEATURES EXACTLY
        for col in FEATURE_COLUMNS:
            if col not in df_input.columns:
                df_input[col] = 0

        df_input = df_input[FEATURE_COLUMNS]

        # Load selected model
        selected_model = request.form.get("model")
        model_file = os.path.join(MODELS_PATH, MODEL_NAMES[selected_model])
        model = joblib.load(model_file)

        # Predict
        pred = model.predict(df_input)[0]
        prediction = "PASS" if pred == 1 else "FAIL"

    return render_template(
        "index.html",
        FEATURE_COLUMNS=FEATURE_COLUMNS,
        models=MODEL_NAMES.keys(),
        prediction=prediction,
        input_values=input_values
    )

if __name__ == "__main__":
    app.run(debug=True)
