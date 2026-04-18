from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import datetime

from utils import create_features

app = Flask(__name__)

# Load models
model = pickle.load(open("model/fraud_model.pkl", "rb"))
encoder = pickle.load(open("model/encoder.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))
columns = pickle.load(open("model/columns.pkl", "rb"))

history = []

# =========================
# PREPROCESS
# =========================

def preprocess(data):
    df = pd.DataFrame([data], columns=[
        "step","type","amount",
        "oldbalanceOrg","newbalanceOrig",
        "oldbalanceDest","newbalanceDest",
        "isFlaggedFraud"
    ])

    df = create_features(df)

    df = df[columns]

    return scaler.transform(df)

# =========================
# HOME
# =========================

@app.route("/")
def home():
    return render_template("index.html")

# =========================
# API (UPDATED LOGIC)
# =========================

@app.route("/api/predict", methods=["POST"])
def api():
    try:
        data = request.json

        type_encoded = encoder.transform([data["type"]])[0]

        input_data = [
            float(data.get("step", 0)),
            type_encoded,
            float(data.get("amount", 0)),
            float(data.get("oldbalanceOrg", 0)),
            float(data.get("newbalanceOrig", 0)),
            float(data.get("oldbalanceDest", 0)),
            float(data.get("newbalanceDest", 0)),
            0
        ]

        processed = preprocess(input_data)

        pred = model.predict(processed)[0]
        prob = model.predict_proba(processed)[0][1]

        risk = round(prob * 100, 2)

        # 🔥 UPDATED DECISION LOGIC (IMPORTANT)
        if risk >= 60:
            level = "HIGH"
            result = "Fraud"
            status = "fraud"

        elif risk >= 30:
            level = "MEDIUM"
            result = "Risk"
            status = "fraud"

        else:
            level = "LOW"
            result = "Safe"
            status = "safe"

        return jsonify({
            "prediction": result,
            "risk": risk,
            "level": level,
            "status": status
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)})

# =========================

if __name__ == "__main__":
    app.run(debug=True)