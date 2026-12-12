# ==============================
# CEP Training Script
# Diabetes + Heart Disease
# ==============================

import os
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


# ----------------------------
# Helper functions
# ----------------------------
def prepare_data(df, target_col):
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    return X, y


def run_training(df, target_col, title):
    print(f"\n=== Training on {title} dataset ===")

    X, y = prepare_data(df, target_col)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num",
             Pipeline([
                 ("imputer", SimpleImputer(strategy="median")),
                 ("scaler", StandardScaler())
             ]),
             X.columns)
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(n_estimators=200),
        "SVM": SVC(probability=True),
        "KNN": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB()
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = []

    for name, model in models.items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("model", model)
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob)
        })

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    print(results_df)

    best_model_name = results_df.iloc[0]["Model"]
    print("\nBest Model:", best_model_name)

    best_model = models[best_model_name]
    final_pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", best_model)
    ])
    final_pipeline.fit(X_train, y_train)

    # SHAP explainability
    try:
        print(f"Generating SHAP explanations for: {title}")
        X_test_trans = final_pipeline.named_steps["prep"].transform(X_test)
        model_for_shap = final_pipeline.named_steps["model"]
        # Prefer TreeExplainer for tree-based models
        if isinstance(model_for_shap, (RandomForestClassifier, DecisionTreeClassifier)):
            explainer = shap.TreeExplainer(model_for_shap)
        else:
            explainer = shap.Explainer(model_for_shap, X_test_trans)
        shap_values = explainer(X_test_trans)

        # Save SHAP summary plot headlessly for later review
        plt.figure()
        shap.summary_plot(shap_values, X_test_trans, feature_names=X.columns, show=False)
        safe_title = title.lower().replace(" ", "_")
        out_path = os.path.join(BASE_DIR, "images", f"shap_summary_{safe_title}.png")
        plt.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"Saved SHAP summary plot to: {out_path}")
    except Exception as e:
        print(f"SHAP generation failed for {title}: {e}")


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":

    # Diabetes dataset
    diabetes = pd.read_csv(os.path.join(BASE_DIR, "data", "diabetes.csv"))
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        diabetes[col] = diabetes[col].replace(0, np.nan)

    run_training(diabetes, "Outcome", "Diabetes (PIMA)")

    # Heart Disease dataset
    heart = pd.read_csv(os.path.join(BASE_DIR, "data", "heart.csv"))
    run_training(heart, "target", "Heart Disease")
