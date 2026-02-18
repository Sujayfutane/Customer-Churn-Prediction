# =========================================================
# CUSTOMER CHURN ANALYSIS
# Explore Data + Handle Categorical Variables
# =========================================================

# -------------------------------
# 1. Import Required Libraries
# -------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# 2. Load Dataset
# -------------------------------
file_path = "customer_churn.csv"   # update path if needed
df = pd.read_csv(file_path)

# -------------------------------
# 3. Dataset Overview
# -------------------------------
print("="*60)
print("DATASET SHAPE")
print("="*60)
print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

print("\nFIRST 5 ROWS")
print("="*60)
print(df.head())

print("\nDATA TYPES")
print("="*60)
print(df.dtypes)

print("\nMISSING VALUES")
print("="*60)
print(df.isnull().sum())

# -------------------------------
# 4. Churn Distribution (Text)
# -------------------------------
print("\nCHURN DISTRIBUTION (COUNT)")
print("="*60)
print(df['Churn'].value_counts())

print("\nCHURN DISTRIBUTION (PERCENTAGE)")
print("="*60)
print(df['Churn'].value_counts(normalize=True) * 100)

# -------------------------------
# 5. Churn Distribution (Plot)
#     Future-proof seaborn code
# -------------------------------
sns.set_style("whitegrid")
colors = ["#4CAF50", "#F44336"]  # Green = No, Red = Yes

plt.figure(figsize=(7, 5))

ax = sns.countplot(
    x='Churn',
    hue='Churn',        # required for palette (no warning)
    data=df,
    palette=colors,
    legend=False
)

plt.title("Customer Churn Distribution", fontsize=14, fontweight='bold')
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

# Value labels
for p in ax.patches:
    ax.annotate(
        f'{int(p.get_height())}',
        (p.get_x() + p.get_width() / 2., p.get_height()),
        ha='center',
        va='bottom',
        fontsize=10,
        fontweight='bold'
    )

plt.tight_layout()
plt.show()

# -------------------------------
# 6. Identify Categorical Columns
# -------------------------------
categorical_cols = df.select_dtypes(include='object').columns

print("\nCATEGORICAL COLUMNS")
print("="*60)
print(categorical_cols)

# -------------------------------
# 7. Label Encoding (Binary)
# -------------------------------
label_encoder = LabelEncoder()

binary_cols = [col for col in categorical_cols if df[col].nunique() == 2]

print("\nBINARY CATEGORICAL COLUMNS (Label Encoding)")
print("="*60)
print(binary_cols)

for col in binary_cols:
    df[col] = label_encoder.fit_transform(df[col])

# -------------------------------
# 8. One-Hot Encoding (Multi-Class)
# -------------------------------
multi_class_cols = [col for col in categorical_cols if df[col].nunique() > 2]

print("\nMULTI-CLASS CATEGORICAL COLUMNS (One-Hot Encoding)")
print("="*60)
print(multi_class_cols)

df = pd.get_dummies(
    df,
    columns=multi_class_cols,
    drop_first=True
)

# -------------------------------
# 9. Final Dataset Check
# -------------------------------
print("\nFINAL DATASET SHAPE")
print("="*60)
print(df.shape)

print("\nFINAL DATA TYPES")
print("="*60)
print(df.dtypes)

print("\nSAMPLE DATA AFTER ENCODING")
print("="*60)
print(df.head())
