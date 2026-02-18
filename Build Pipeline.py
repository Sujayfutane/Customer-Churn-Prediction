# =========================================================
# CUSTOMER CHURN PREDICTION - FULL PIPELINE (BULLETPROOF)
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay
)

# ---------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------
df = pd.read_csv("customer_churn.csv")

# ---------------------------------------------------------
# 2. Detect Target Column
# ---------------------------------------------------------
target_col = None
for col in df.columns:
    if col.lower().strip() == "churn":
        target_col = col
        break

if target_col is None:
    raise KeyError("❌ Churn column not found")

# ---------------------------------------------------------
# 3. INSPECT TARGET VALUES (DEBUG SAFE)
# ---------------------------------------------------------
print("\n🔍 Raw Churn Values:")
print(df[target_col].value_counts(dropna=False))

# ---------------------------------------------------------
# 4. ROBUST TARGET CLEANING (FIX)
# ---------------------------------------------------------
def clean_churn(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip().lower()
    if x in ["yes", "y", "1", "true"]:
        return 1
    if x in ["no", "n", "0", "false"]:
        return 0
    return np.nan

df[target_col] = df[target_col].apply(clean_churn)

# ---------------------------------------------------------
# 5. VALIDATE TARGET AFTER CLEANING
# ---------------------------------------------------------
print("\n✅ Cleaned Churn Values:")
print(df[target_col].value_counts(dropna=False))

if df[target_col].dropna().shape[0] == 0:
    raise ValueError("❌ No valid churn labels after cleaning. Check dataset.")

# Drop rows where churn is missing
df = df.dropna(subset=[target_col])

# ---------------------------------------------------------
# 6. Train-Test Split
# ---------------------------------------------------------
X = df.drop(columns=[target_col])
y = df[target_col].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\n📦 Dataset size after cleaning:", df.shape)

# ---------------------------------------------------------
# 7. Feature Type Detection
# ---------------------------------------------------------
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

# ---------------------------------------------------------
# 8. Preprocessing Pipelines
# ---------------------------------------------------------
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# ---------------------------------------------------------
# 9. Full Pipeline
# ---------------------------------------------------------
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# ---------------------------------------------------------
# 10. Train Model
# ---------------------------------------------------------
pipeline.fit(X_train, y_train)
print("\n✅ Pipeline trained successfully")

# ---------------------------------------------------------
# 11. Evaluation
# ---------------------------------------------------------
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("\n📊 MODEL PERFORMANCE")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, cmap="Blues"
)
plt.title("Confusion Matrix")
plt.show()

print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))
RocCurveDisplay.from_predictions(y_test, y_prob)
plt.title("ROC Curve")
plt.show()

# ---------------------------------------------------------
# 12. END-TO-END TEST
# ---------------------------------------------------------
sample = X_test.iloc[[0]]
pred = pipeline.predict(sample)[0]
prob = pipeline.predict_proba(sample)[0][1]

print("\n🔍 END-TO-END PIPELINE TEST")
print("Prediction:", "Churn" if pred == 1 else "No Churn")
print("Churn Probability:", round(prob, 3))
