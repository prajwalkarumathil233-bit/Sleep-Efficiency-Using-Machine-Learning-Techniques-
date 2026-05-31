import shap
import numpy as np
import joblib
import logging
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from datetime import datetime

# LOGGER SETUP
logging.basicConfig(
    filename="sleep_api.log",
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.info("Starting Sleep Efficiency Prediction API...")

# FLASK APP INIT
app = Flask(__name__)
CORS(app)

# MODEL LOADING
MODEL_PATH = "sleep_efficiency_model.pkl"
try:
    model = joblib.load(MODEL_PATH)
    logging.info("Model loaded successfully.")
except Exception as e:
    logging.error(f"Model loading failed: {e}")
    raise RuntimeError("Could not load model. Please check the file path.")

# FEATURE LIST
FEATURE_NAMES = [
    'Age', 'Gender', 'Sleep duration', 'REM sleep percentage',
    'Deep sleep percentage', 'Light sleep percentage', 'Awakenings',
    'Caffeine consumption', 'Alcohol consumption',
    'Smoking status', 'Exercise frequency', 'Bed_Hour', 'Wake_Hour'
]

# INPUT VALIDATION
def validate_input(data):
    required_fields = [
        'Age', 'Gender', 'Sleep duration', 'REM sleep percentage',
        'Deep sleep percentage', 'Light sleep percentage', 'Awakenings',
        'Caffeine consumption', 'Alcohol consumption',
        'Smoking status', 'Exercise frequency',
        'Bedtime', 'Wakeup time'
    ]
    missing = [f for f in required_fields if f not in data]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")

# TIME FEATURE EXTRACTOR
def extract_hour_features(bedtime_str, wakeup_str):
    try:
        bedtime = pd.to_datetime(bedtime_str, errors='coerce')
        wakeup = pd.to_datetime(wakeup_str, errors='coerce')
        if bedtime is None or wakeup is None:
            raise ValueError("Invalid time format")
        bed_hour = bedtime.hour + bedtime.minute / 60
        wake_hour = wakeup.hour + wakeup.minute / 60
        return bed_hour, wake_hour
    except Exception as e:
        logging.error(f"Time conversion error: {e}")
        raise ValueError("Invalid date/time format")

# FEATURE BUILDER
def build_feature_array(data):
    gender = 1 if data['Gender'].lower() == 'male' else 0
    smoking = 1 if data['Smoking status'].lower() in ['yes', 'smoker'] else 0
    bed_hour, wake_hour = extract_hour_features(data['Bedtime'], data['Wakeup time'])

    features = [
        data['Age'], gender, data['Sleep duration'],
        data['REM sleep percentage'], data['Deep sleep percentage'],
        data['Light sleep percentage'], data['Awakenings'],
        data['Caffeine consumption'], data['Alcohol consumption'],
        smoking, data['Exercise frequency'], bed_hour, wake_hour
    ]
    return np.array([features])

# SHAP EXPLAINER
def compute_shap_explanation(features_array):
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(features_array)[0]
        explanation = [
            {
                "feature": name,
                "input_value": float(val),
                "impact": float(shap_val)
            }
            for name, val, shap_val in zip(FEATURE_NAMES, features_array[0], shap_values)
        ]
        explanation_sorted = sorted(explanation, key=lambda x: abs(x["impact"]), reverse=True)
        return explanation_sorted
    except Exception as e:
        logging.error(f"SHAP error: {e}")
        traceback.print_exc()
        raise RuntimeError("Failed to compute SHAP explanation")

# HEALTH CHECK ROUTE
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Sleep Efficiency Prediction API is running.",
        "status": "OK"
    })

# PREDICT ROUTE
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        logging.info(f"Incoming data: {data}")
        validate_input(data)

        features_array = build_feature_array(data)
        prediction = model.predict(features_array)[0]
        explanation = compute_shap_explanation(features_array)

        response = {
            "predicted_efficiency": round(float(prediction), 2),
            "explanation": explanation,
            "status": "success",
            "message": "Prediction and explanation generated successfully"
        }
        logging.info(f"Prediction successful: {response}")
        return jsonify(response)

    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return jsonify({"error": str(e), "status": "failed"}), 500

# GET FEATURE LIST
@app.route("/features", methods=["GET"])
def features():
    return jsonify({
        "features": FEATURE_NAMES,
        "count": len(FEATURE_NAMES)
    })

# API DOCUMENTATION
@app.route("/docs", methods=["GET"])
def documentation():
    return jsonify({
        "endpoints": {
            "/predict": "POST - Send sleep data and get prediction",
            "/features": "GET - List all model features",
            "/": "GET - API status check"
        },
        "input_format": {
            "Age": "int",
            "Gender": "male/female",
            "Sleep duration": "float (hours)",
            "REM sleep percentage": "float",
            "Deep sleep percentage": "float",
            "Light sleep percentage": "float",
            "Awakenings": "int",
            "Caffeine consumption": "float (mg)",
            "Alcohol consumption": "float",
            "Smoking status": "yes/no",
            "Exercise frequency": "int (days per week)",
            "Bedtime": "YYYY-MM-DD HH:MM format",
            "Wakeup time": "YYYY-MM-DD HH:MM format"
        }
    })

# RUN APP
if __name__ == "__main__":
    logging.info("Running API in debug mode...")
    app.run(host="0.0.0.0", port=5000, debug=True)
