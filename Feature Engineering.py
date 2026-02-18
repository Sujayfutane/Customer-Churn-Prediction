# =========================================================
# FEATURE ENGINEERING - CUSTOMER CHURN (ERROR-FREE)
# =========================================================

import pandas as pd
import numpy as np

# ---------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------
df = pd.read_csv("customer_churn.csv")

# ---------------------------------------------------------
# 2. Basic Cleaning
# ---------------------------------------------------------
# Convert TotalCharges safely
if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

df.fillna(0, inplace=True)

# ---------------------------------------------------------
# 3. Detect TENURE column (CRITICAL FIX)
# ---------------------------------------------------------
tenure_col = None
for col in df.columns:
    if col.lower() == "tenure" or "tenure" in col.lower():
        tenure_col = col
        break

if tenure_col is None:
    raise KeyError("❌ Tenure column not found in dataset")

print(f"✅ Tenure column used: {tenure_col}")

# ---------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------

# ======================
# CUSTOMER VALUE
# ======================

# 1️⃣ Customer Lifetime Value (CLV)
df['Customer_Lifetime_Value'] = df['MonthlyCharges'] * df[tenure_col]

# 2️⃣ Average Monthly Spend
df['Avg_Monthly_Spend'] = np.where(
    df[tenure_col] > 0,
    df['TotalCharges'] / df[tenure_col],
    0
)

# 3️⃣ High Value Customer Flag
df['High_Value_Customer'] = (
    df['Customer_Lifetime_Value'] > df['Customer_Lifetime_Value'].median()
).astype(int)

# ======================
# PAYMENT BEHAVIOR
# ======================

# 4️⃣ Payment Efficiency
df['Payment_Efficiency'] = np.where(
    df['MonthlyCharges'] > 0,
    df['Avg_Monthly_Spend'] / df['MonthlyCharges'],
    0
)

# 5️⃣ Billing Gap
df['Billing_Gap'] = df['Avg_Monthly_Spend'] - df['MonthlyCharges']

# ======================
# SERVICE USAGE
# ======================

service_cols = [
    'PhoneService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies'
]

available_services = [c for c in service_cols if c in df.columns]

# 6️⃣ Service Count
df['Service_Count'] = df[available_services].apply(
    lambda x: (x == 'Yes').sum(), axis=1
)

# 7️⃣ Average Cost per Service
df['Avg_Cost_per_Service'] = np.where(
    df['Service_Count'] > 0,
    df['MonthlyCharges'] / df['Service_Count'],
    df['MonthlyCharges']
)

# ======================
# TENURE BEHAVIOR
# ======================

def tenure_bucket(t):
    if t <= 12:
        return '0-1 Year'
    elif t <= 24:
        return '1-2 Years'
    elif t <= 48:
        return '2-4 Years'
    else:
        return '4+ Years'

# 8️⃣ Tenure Group
df['Tenure_Group'] = df[tenure_col].apply(tenure_bucket)

# 9️⃣ Tenure Stability Score
df['Tenure_Stability'] = df[tenure_col] / df[tenure_col].max()

# ======================
# RISK FLAGS
# ======================

# 🔟 Contract Risk
if 'Contract' in df.columns:
    df['High_Contract_Risk'] = (df['Contract'] == 'Month-to-month').astype(int)

# 1️⃣1️⃣ Auto Payment Flag
if 'PaymentMethod' in df.columns:
    df['Auto_Payment'] = df['PaymentMethod'].str.contains(
        'automatic', case=False
    ).astype(int)

# 1️⃣2️⃣ Senior Citizen Risk
if 'SeniorCitizen' in df.columns:
    df['Senior_Risk'] = df['SeniorCitizen']

# ---------------------------------------------------------
# 5. Encode Categorical Columns
# ---------------------------------------------------------
df = pd.get_dummies(df, drop_first=True)

# ---------------------------------------------------------
# 6. Final Validation
# ---------------------------------------------------------
print("\n✅ FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
print("Final Dataset Shape:", df.shape)

engineered_features = [
    'Customer_Lifetime_Value',
    'Avg_Monthly_Spend',
    'Payment_Efficiency',
    'Billing_Gap',
    'Service_Count',
    'Avg_Cost_per_Service',
    'Tenure_Stability',
    'High_Value_Customer'
]

print("\nEngineered Features Present:")
print([c for c in df.columns if any(f in c for f in engineered_features)])

print("\nSample Data:")
print(df.head())
