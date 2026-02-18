# ======================================
# CUSTOMER CHURN - EXPLORE & UNDERSTAND
# ======================================

# -------------------------------
# 1. Import Required Libraries
# -------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 2. Load the Dataset
# -------------------------------
file_path = "customer_churn.csv"
df = pd.read_csv(file_path)

# -------------------------------
# 3. Basic Dataset Information
# -------------------------------
print("="*50)
print("DATASET SHAPE")
print("="*50)
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\nFIRST 5 ROWS")
print("="*50)
print(df.head())

print("\nLAST 5 ROWS")
print("="*50)
print(df.tail())

# -------------------------------
# 4. Data Types & Missing Values
# -------------------------------
print("\nDATA TYPES")
print("="*50)
print(df.dtypes)

print("\nMISSING VALUES")
print("="*50)
print(df.isnull().sum())

# -------------------------------
# 5. Statistical Summary
# -------------------------------
print("\nSTATISTICAL SUMMARY")
print("="*50)
print(df.describe())

# -------------------------------
# 6. Churn Distribution (Counts & Percentage)
# -------------------------------
print("\nCHURN DISTRIBUTION (COUNT)")
print("="*50)
print(df['Churn'].value_counts())

print("\nCHURN DISTRIBUTION (PERCENTAGE)")
print("="*50)
print(df['Churn'].value_counts(normalize=True) * 100)

# -------------------------------
# 7. Visualization Settings
# -------------------------------
sns.set_style("whitegrid")

# Custom colors
colors = ["#4CAF50", "#F44336"]  # Green = No Churn, Red = Churn

# -------------------------------
# 8. Churn Count Plot (Attractive)
# -------------------------------
plt.figure(figsize=(7, 5))

ax = sns.countplot(
    x='Churn',
    data=df,
    palette=colors
)

plt.title("Customer Churn Distribution", fontsize=14, fontweight='bold')
plt.xlabel("Churn Status", fontsize=11)
plt.ylabel("Number of Customers", fontsize=11)

# Add value labels on bars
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
# 9. Churn Percentage (Donut Chart)
# -------------------------------
churn_counts = df['Churn'].value_counts()

plt.figure(figsize=(6, 6))
plt.pie(
    churn_counts,
    labels=churn_counts.index,
    autopct='%1.1f%%',
    startangle=90,
    colors=colors,
    wedgeprops={'edgecolor': 'white', 'width': 0.4}
)

plt.title("Customer Churn Percentage", fontsize=14, fontweight='bold')
plt.show()
