# Smart Disease Prediction with Explainable AI

A machine learning project that predicts diabetes and heart disease, and explains *why* the model made each prediction using SHAP values. Built as the Complex Engineering Problem (CEP) for CEN4003 Data Warehousing and Mining at NUTECH, Fall 2025.

Most prediction demos stop at accuracy. This one focuses on the explanation: which factors pushed the risk up, which pushed it down, and by how much — the part a doctor or patient actually needs.

## What is inside

- `app.py` — Streamlit app. Pick a dataset, train the model, see metrics and SHAP explanations.
- `train.py` — trains and compares six classifiers (Logistic Regression, Decision Tree, Random Forest, SVM, KNN, Naive Bayes) and saves SHAP summary plots.
- `data/diabetes.csv` — PIMA diabetes dataset, 768 rows, target `Outcome`.
- `data/heart.csv` — heart disease dataset, 1,025 rows, target `target`.
- `images/` — SHAP summary plots from the training run.
- `CEP-report.pdf` — the full CEP report.

Zero values in clinical features of the diabetes data (glucose, blood pressure, insulin and so on) are treated as missing and imputed, since a real reading of zero is not possible.

## Run it

```
pip install -r requirements.txt
python train.py
streamlit run app.py
```

In the app sidebar, select Diabetes (PIMA) or Heart Disease, optionally upload your own CSV with the same columns, and click Train Model.

## What the explanations show

For diabetes, glucose and BMI carry most of the weight — high values push the prediction strongly towards diabetes, which matches clinical knowledge. For heart disease, chest pain type, maximum heart rate and ST depression matter most. The SHAP plots in `images/` show the full picture.

## Honest note on the scores

The heart dataset as published contains many duplicate rows, so test scores on it look better than they really are (Random Forest reaches 100%). The diabetes results are the realistic ones. The data is kept as-is to match the CEP report.

## Author

Muhammad Talha — Computer Engineering, NUTECH Islamabad.
