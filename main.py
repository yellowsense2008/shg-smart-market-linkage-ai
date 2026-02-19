from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import shap

# Initialize FastAPI app
app = FastAPI(title="SHG Smart Market Linkage API")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For demo purposes
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load saved model and preprocessing objects
xgb_model = joblib.load("xgb_buyer_model.pkl")
le_district = joblib.load("le_district.pkl")
le_category = joblib.load("le_category.pkl")
le_target = joblib.load("le_target.pkl")
scaler = joblib.load("scaler.pkl")

# Create SHAP explainer
explainer = shap.TreeExplainer(xgb_model)


# Define request schema
class SHGInput(BaseModel):
    district: str
    product_category: str
    unit_price: float
    monthly_production_capacity: int
    inventory_status: int
    historical_monthly_revenue: float
    avg_customer_feedback_score: float
    on_time_delivery_rate: float
    repeat_buyer_rate: float


@app.get("/")
def home():
    return {"message": "SHG Smart Market Linkage API is running."}


@app.post("/predict")
def predict_buyer(data: SHGInput):

    input_df = pd.DataFrame([data.dict()])

    # -----------------------------
    # Validation Layer (Production Safe)
    # -----------------------------

    if input_df["district"][0] not in le_district.classes_:
        return {
            "error": f"District '{input_df['district'][0]}' not supported in current model version.",
            "supported_districts": list(le_district.classes_)
        }

    if input_df["product_category"][0] not in le_category.classes_:
        return {
            "error": f"Product category '{input_df['product_category'][0]}' not supported in current model version.",
            "supported_categories": list(le_category.classes_)
        }

    # Encode categorical features
    input_df["district"] = le_district.transform(input_df["district"])
    input_df["product_category"] = le_category.transform(input_df["product_category"])

    # -----------------------------
    # Normalize percentage inputs (accept 0-1 or 0-100)
    # -----------------------------

    if input_df["on_time_delivery_rate"][0] > 1:
        input_df["on_time_delivery_rate"] = input_df["on_time_delivery_rate"] / 100

    if input_df["repeat_buyer_rate"][0] > 1:
        input_df["repeat_buyer_rate"] = input_df["repeat_buyer_rate"] / 100

    # -----------------------------
    # Model Prediction
    # -----------------------------

    prediction = xgb_model.predict(input_df)[0]
    probabilities = xgb_model.predict_proba(input_df)[0]

    predicted_label = le_target.inverse_transform([prediction])[0]
    confidence = float(np.max(probabilities))

    # Confidence level logic
    if confidence >= 0.80:
        confidence_level = "High"
    elif confidence >= 0.60:
        confidence_level = "Medium"
    else:
        confidence_level = "Low"

    # Probability breakdown
    class_labels = le_target.classes_
    probability_breakdown = {
        class_labels[i]: round(float(probabilities[i]), 3)
        for i in range(len(class_labels))
    }

    # -----------------------------
    # SHAP Explainability
    # -----------------------------

    shap_explanation = explainer(input_df)
    shap_array = shap_explanation.values  # Shape: (1, n_features, n_classes)

    shap_values_for_class = shap_array[0, :, prediction]

    feature_importance = dict(
        zip(input_df.columns, shap_values_for_class)
    )

    sorted_features = sorted(
        feature_importance.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:2]

    explanation_text = []

    for feature, value in sorted_features:
        if value > 0:
            explanation_text.append(
                f"High {feature.replace('_',' ')} increases suitability"
            )
        else:
            explanation_text.append(
                f"Lower {feature.replace('_',' ')} reduces suitability"
            )

    # -----------------------------
    # Final Response
    # -----------------------------

    return {
        "recommended_buyer_type": predicted_label,
        "confidence_score": round(confidence, 3),
        "confidence_level": confidence_level,
        "probability_breakdown": probability_breakdown,
        "key_factors": explanation_text
    }