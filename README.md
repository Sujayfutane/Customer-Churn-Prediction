📊 Customer Churn Prediction – End-to-End Machine Learning Project
🔍 Project Overview

Customer churn is a critical business problem where companies aim to identify customers who are likely to stop using their services.
This project builds a complete end-to-end machine learning pipeline to predict customer churn using structured customer data.

The project follows industry-standard data science workflow, from data exploration to model deployment-ready pipelines.

🎯 Objectives

Understand customer behavior patterns

Engineer meaningful business features

Select the most impactful features

Build a robust preprocessing + modeling pipeline

Evaluate model performance using standard ML metrics

Create a reusable and production-ready pipeline

🧩 Dataset

File: customer_churn.csv

Target Variable: Churn

Yes → Customer churned

No → Customer retained

Features include:

Demographics

Service subscriptions

Contract details

Billing & payment information

Tenure & usage patterns

🛠️ Technologies & Libraries

Python 3.13

Pandas – data manipulation

NumPy – numerical operations

Matplotlib – visualizations

Scikit-Learn – preprocessing, modeling, pipelines, evaluation

📁 Project Structure
Customer Churn Prediction/
│
├── customer_churn (2).csv
├── Explore & Understand.py
├── Handle Categorical Data.py
├── Feature Scaling.py
├── Outlier Detection.py
├── Feature Engineering.py
├── Feature Selection.py
├── Build Pipeline.py
└── README.md

🔎 Step-by-Step Workflow
1️⃣ Exploratory Data Analysis (EDA)

Loaded dataset and inspected structure

Checked data types and missing values

Analyzed churn distribution

Visualized key patterns using colorful, readable charts

2️⃣ Categorical Data Handling

Applied:

Label Encoding for binary variables

One-Hot Encoding for multi-category features

Ensured compatibility with ML models

Avoided deprecated seaborn behavior

3️⃣ Feature Scaling

Implemented:

Min-Max Scaling

Standard Scaling

Compared effects on numeric features

Prepared data for distance-based models

4️⃣ Outlier Detection & Handling

Identified outliers using:

IQR Method

Z-Score Method

Visualized outliers

Ensured outliers did not distort model learning

5️⃣ Feature Engineering

Created meaningful business-driven features such as:

Customer Lifetime Value (CLV)

Average Monthly Spend

Payment Efficiency

Billing Gap

Service Count

Average Cost per Service

Tenure Groups

High-Value Customer Flag

Contract Risk & Auto-Payment Flags

✔ Implemented dynamic column detection (e.g., tenure)
✔ Prevented hard-coded column errors
✔ Fully error-resilient feature logic

6️⃣ Feature Selection

Used two complementary approaches:

Correlation Analysis

Identified linear relationships with churn

Random Forest Feature Importance

Captured non-linear interactions

🎨 Visualized results using color-coded and gradient plots
📌 Selected the most impactful features for modeling

7️⃣ End-to-End ML Pipeline

Built a production-ready Scikit-Learn pipeline:

Numeric preprocessing:

Median imputation

Standard scaling

Categorical preprocessing:

Mode imputation

One-hot encoding

Model:

Logistic Regression (class-balanced)

✔ Prevents data leakage
✔ Single .fit() and .predict() workflow
✔ Reusable for training & inference

8️⃣ Model Evaluation

Evaluated the model using:

Accuracy

Precision, Recall, F1-Score

Confusion Matrix

ROC-AUC Curve

Also tested:

Single-row end-to-end prediction

Verified full pipeline functionality

📈 Results Summary

Successfully built a clean, stable, and scalable ML solution

Pipeline handles:

Missing values

Dirty target labels

Mixed data types

Ready for:

Model tuning

Deployment

Business integration

🧠 Key Learnings

Importance of defensive data cleaning

Avoiding hard-coded column dependencies

Using pipelines to prevent data leakage

Combining statistical and tree-based feature selection

Writing error-proof, production-quality ML code

🚀 Future Enhancements

Try advanced models (Random Forest, XGBoost)

Hyperparameter tuning with GridSearchCV

Model persistence using joblib

Streamlit / Flask deployment

Business KPI-focused dashboards
