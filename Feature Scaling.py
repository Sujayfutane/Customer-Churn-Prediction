# =========================================================
# FEATURE SCALING WITH VISUAL COMPARISON (ATTRACTIVE)
# =========================================================

# -------------------------------
# 1. Import Libraries
# -------------------------------
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# -------------------------------
# 2. Load Dataset
# -------------------------------
file_path = "customer_churn.csv"
df = pd.read_csv(file_path)

# -------------------------------
# 3. Encode Categorical Data
# -------------------------------
df = pd.get_dummies(df, drop_first=True)

# -------------------------------
# 4. Auto-Detect Target Column
# -------------------------------
target_col = [col for col in df.columns if col.lower().startswith("churn")][0]
print(f"Target Column Detected: {target_col}")

X = df.drop(columns=[target_col])
y = df[target_col]

# -------------------------------
# 5. Apply Min-Max Scaling
# -------------------------------
minmax_scaler = MinMaxScaler()
X_minmax = minmax_scaler.fit_transform(X)
X_minmax_df = pd.DataFrame(X_minmax, columns=X.columns)

# -------------------------------
# 6. Apply Standard Scaling
# -------------------------------
standard_scaler = StandardScaler()
X_standard = standard_scaler.fit_transform(X)
X_standard_df = pd.DataFrame(X_standard, columns=X.columns)

# -------------------------------
# 7. Statistical Comparison
# -------------------------------
print("\nORIGINAL DATA")
print(X.describe().loc[['min', 'mean', 'max']])

print("\nMIN-MAX SCALED DATA")
print(X_minmax_df.describe().loc[['min', 'mean', 'max']])

print("\nSTANDARD SCALED DATA")
print(X_standard_df.describe().loc[['min', 'mean', 'max']])

# -------------------------------
# 8. Attractive Visual Comparison
# -------------------------------
feature = X.columns[0]  # Example feature

plt.figure(figsize=(9, 5))

plt.hist(
    X[feature],
    bins=30,
    color="#2196F3",        # Blue
    alpha=0.6,
    label="Original",
    edgecolor="black"
)

plt.hist(
    X_minmax_df[feature],
    bins=30,
    color="#4CAF50",        # Green
    alpha=0.6,
    label="Min-Max Scaled",
    edgecolor="black"
)

plt.hist(
    X_standard_df[feature],
    bins=30,
    color="#F44336",        # Red
    alpha=0.6,
    label="Standard Scaled",
    edgecolor="black"
)

plt.title(f"Feature Scaling Comparison: {feature}", fontsize=14, fontweight="bold")
plt.xlabel("Feature Value", fontsize=11)
plt.ylabel("Frequency", fontsize=11)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()
