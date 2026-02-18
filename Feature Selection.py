# =========================================================
# FEATURE SELECTION - COLORFUL & ATTRACTIVE VERSION
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------
df = pd.read_csv("customer_churn.csv")

# ---------------------------------------------------------
# 2. Detect Target Column
# ---------------------------------------------------------
target_col = None
for col in df.columns:
    if col.lower() == "churn" or "churn_yes" in col.lower():
        target_col = col
        break

if target_col is None:
    raise KeyError("❌ Churn column not found")

print(f"✅ Target column detected: {target_col}")

# Convert churn to numeric if needed
if df[target_col].dtype == "object":
    df[target_col] = df[target_col].map({"Yes": 1, "No": 0})

# ---------------------------------------------------------
# 3. Keep Numeric Columns Only
# ---------------------------------------------------------
numeric_df = df.select_dtypes(include=np.number)

# =========================================================
# 🔵 PART 1: CORRELATION ANALYSIS (COLORFUL)
# =========================================================

correlation = (
    numeric_df.corr()[target_col]
    .drop(target_col)
    .sort_values()
)

plt.figure(figsize=(11, 7))

colors = [
    "#E74C3C" if abs(v) > 0.35 else
    "#F39C12" if abs(v) > 0.2 else
    "#3498DB"
    for v in correlation.values
]

bars = plt.barh(
    correlation.index,
    correlation.values,
    color=colors,
    edgecolor="black"
)

plt.axvline(0, color="black", linewidth=1)
plt.xlabel("Correlation Strength", fontsize=11)
plt.title("🔗 Feature Correlation with Churn", fontsize=14, weight="bold")
plt.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# =========================================================
# 🟢 PART 2: FEATURE IMPORTANCE (RANDOM FOREST)
# =========================================================

X = numeric_df.drop(columns=[target_col])
y = numeric_df[target_col]

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

rf.fit(X, y)

importances = (
    pd.Series(rf.feature_importances_, index=X.columns)
    .sort_values(ascending=False)
)

top_n = 15
top_features = importances.head(top_n)

plt.figure(figsize=(11, 7))

gradient_colors = plt.cm.viridis(
    np.linspace(0.2, 0.9, top_n)
)

bars = plt.barh(
    top_features.index[::-1],
    top_features.values[::-1],
    color=gradient_colors,
    edgecolor="black"
)

plt.xlabel("Importance Score", fontsize=11)
plt.title("🌳 Top 15 Features (Random Forest Importance)", fontsize=14, weight="bold")
plt.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# =========================================================
# 🟣 PART 3: SELECT IMPORTANT FEATURES
# =========================================================

threshold = importances.mean()
important_features = importances[importances > threshold].index.tolist()

print("\n✅ Selected Important Features:")
for f in important_features:
    print(f"• {f}")

# ---------------------------------------------------------
# 4. Final Dataset After Feature Selection
# ---------------------------------------------------------
final_df = df[important_features + [target_col]]

print("\n📦 Final Dataset Shape:", final_df.shape)
print("\n📊 Sample Data:")
print(final_df.head())
