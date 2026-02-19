import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")   # Disable GUI backend
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
df = pd.read_csv("synthetic_shg_data.csv")

# Encode categorical columns
le_district = LabelEncoder()
le_category = LabelEncoder()
le_target = LabelEncoder()

df["district"] = le_district.fit_transform(df["district"])
df["product_category"] = le_category.fit_transform(df["product_category"])
df["recommended_buyer_type"] = le_target.fit_transform(df["recommended_buyer_type"])

# Separate features and target
X = df.drop("recommended_buyer_type", axis=1)
y = df["recommended_buyer_type"]

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Keep original copies for XGBoost and SHAP
X_train_original = X_train.copy()
X_test_original = X_test.copy()

from sklearn.preprocessing import StandardScaler

# Scale numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Balanced Logistic Regression
model = LogisticRegression(max_iter=2000, class_weight="balanced")

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Balanced Baseline Model Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

from xgboost import XGBClassifier
from sklearn.metrics import classification_report

# XGBoost Model
xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=len(le_target.classes_),
    eval_metric="mlogloss",
    use_label_encoder=False,
    random_state=42
)

xgb_model.fit(X_train_original, y_train)

# Predictions
y_pred_xgb = xgb_model.predict(X_test_original)

accuracy_xgb = accuracy_score(y_test, y_pred_xgb)

print("\nXGBoost Model Accuracy:", accuracy_xgb)
print("\nXGBoost Classification Report:")
print(classification_report(y_test, y_pred_xgb, target_names=le_target.classes_))

# Save the best model (XGBoost)
joblib.dump(xgb_model, "xgb_buyer_model.pkl")

# Save encoders and scaler
joblib.dump(le_district, "le_district.pkl")
joblib.dump(le_category, "le_category.pkl")
joblib.dump(le_target, "le_target.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and preprocessing objects saved successfully!")

# Confusion Matrix for XGBoost
cm = confusion_matrix(y_test, y_pred_xgb)

plt.figure(figsize=(8,6))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix - XGBoost")

tick_marks = np.arange(len(le_target.classes_))
plt.xticks(tick_marks, le_target.classes_, rotation=45)
plt.yticks(tick_marks, le_target.classes_)

plt.ylabel("Actual Label")
plt.xlabel("Predicted Label")

# Add numbers inside matrix
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig("confusion_matrix.png")


print("\nConfusion matrix saved as confusion_matrix.png")

import shap

# Create SHAP explainer for XGBoost
explainer = shap.TreeExplainer(xgb_model)

# Calculate SHAP values
shap_values = explainer.shap_values(X_test_original)

# Global feature importance plot
shap.summary_plot(
    shap_values,
    X_test_original,
    show=False
)

import matplotlib.pyplot as plt
plt.tight_layout()
plt.savefig("shap_global_importance.png")
plt.close()

print("\nSHAP global feature importance saved as shap_global_importance.png")

# Local SHAP explanation for one instance
sample_index = 0
sample_data = X_test_original.iloc[sample_index]

# Predict class
predicted_class = xgb_model.predict(
    X_test_original.iloc[[sample_index]]
)[0]

predicted_label = le_target.inverse_transform([predicted_class])[0]

print("\nSelected SHG Sample Index:", sample_index)
print("Predicted Buyer Type:", predicted_label)

# Create explanation object
shap_explanation = explainer(
    X_test_original.iloc[[sample_index]]
)

# Select predicted class explanation
shap_explanation_single = shap_explanation[:, :, predicted_class]

# Waterfall plot (stable for multi-class)
shap.plots.waterfall(
    shap_explanation_single[0],
    show=False
)

plt.tight_layout()
plt.savefig("shap_local_explanation.png")
plt.close()

print("SHAP local explanation saved as shap_local_explanation.png")