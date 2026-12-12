import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import shap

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

from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report, roc_curve)

# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="CEP Smart Disease Prediction",
    page_icon="⚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== CUSTOM CSS =====
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    .stApp {
        background-color: #0f172a;
        color: #e2e8f0;
    }
    h1 {
        color: #ffffff;
        font-family: 'Segoe UI', sans-serif;
        font-weight: 700;
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 30px;
        box-shadow: 0 8px 16px rgba(0,0,0,0.3);
    }
    h2, h3 {
        color: #f1f5f9;
        font-family: 'Segoe UI', sans-serif;
    }
    .metric-card {
        background: #1e293b;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        color: #e2e8f0;
    }
    .stMetric {
        background-color: #1e293b;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #334155;
    }
    .stMetric label {
        color: #94a3b8 !important;
        font-weight: 600;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 24px;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 12px 24px;
        border-radius: 8px;
        font-size: 16px;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        box-shadow: 0 6px 12px rgba(102, 126, 234, 0.4);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    }
    div[data-testid="stExpander"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
    }
    div[data-testid="stExpander"] summary {
        color: #f1f5f9 !important;
    }
    .stDataFrame {
        background-color: #1e293b;
    }
    div[data-baseweb="select"] {
        background-color: #1e293b;
    }
    input, textarea, select {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
        border: 1px solid #334155 !important;
    }
    .stRadio label {
        color: #e2e8f0 !important;
    }
    .stSelectbox label, .stFileUploader label, .stNumberInput label {
        color: #e2e8f0 !important;
    }
    div[data-testid="stMarkdownContainer"] p {
        color: #cbd5e1;
    }
    </style>
""", unsafe_allow_html=True)

# ===== HEADER =====
st.markdown("<h1>Smart Disease Prediction with Explainable AI</h1>", unsafe_allow_html=True)

# ===== SIDEBAR =====
with st.sidebar:
    st.markdown("### Configuration Panel")
    st.markdown("---")
    
    # Navigation
    page = st.radio(
        "Navigate",
        ["Home", "Analysis", "Prediction"],
        index=1
    )
    
    st.markdown("---")
    
    dataset = st.selectbox(
        "Select Dataset",
        ["Diabetes (PIMA)", "Heart Disease"],
        help="Choose the disease dataset to analyze"
    )
    
    uploaded = st.file_uploader(
        "Upload Custom CSV (Optional)",
        type=["csv"],
        help="Upload your own dataset if you have one"
    )
    
    st.markdown("---")
    
    model_name = st.selectbox(
        "Choose Model",
        ["Logistic Regression", "Decision Tree", "Random Forest", 
         "SVM", "KNN", "Naive Bayes"],
        index=2,
        help="Select machine learning algorithm"
    )
    
    st.markdown("---")
    
    train_button = st.button("Train Model", use_container_width=True)

# ===== HOME PAGE =====
if page == "Home":
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Welcome to Disease Prediction System")
        st.markdown("""
        This application uses **Machine Learning** to predict disease outcomes. 
        It shows you which factors are most important in making predictions.
        
        #### Key Features:
        - **Multiple Models**: Choose from 6 different prediction methods
        - **Feature Analysis**: See which measurements matter most
        - **Charts and Graphs**: View your data and results visually
        - **Easy Training**: Train models with one click
        
        #### Available Datasets:
        - **Diabetes**: Predict diabetes from health measurements
        - **Heart Disease**: Predict heart disease risk
        
        #### How to Use:
        1. Pick a dataset from the left sidebar
        2. Choose a machine learning model
        3. Click "Train Model" to start
        4. View results in the Analysis tab
        """)
    
    with col2:
        st.info("### System Information")
        st.metric("Available Models", "6")
        st.metric("Datasets", "2")
        st.metric("Visualization Types", "5+")
        
        st.success("### Ready to Start")
        st.write("Go to **Analysis** to begin!")

# ===== LOAD DATA =====
if uploaded is not None:
    df = pd.read_csv(uploaded)
    data_source = "Custom Upload"
else:
    fallback_path = "diabetes.csv" if dataset == "Diabetes (PIMA)" else "heart.csv"
    try:
        df = pd.read_csv(fallback_path)
        data_source = "Bundled Dataset"
    except Exception as e:
        st.error(f"❌ Failed to load dataset: {e}")
        st.stop()

if dataset == "Diabetes (PIMA)":
    target_col = "Outcome"
    # Only replace zeros with NaN if the columns exist
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
else:
    target_col = "target"

# Check if target column exists
if target_col not in df.columns:
    st.error(f"❌ Error: Column '{target_col}' not found in the uploaded file. Please ensure the dataset matches the selected type.")
    st.write("**Available columns:**", list(df.columns))
    st.stop()

X = df.drop(columns=[target_col])
y = df[target_col].astype(int)

# ===== ANALYSIS PAGE =====
if page == "Analysis":
    # Dataset Overview
    st.markdown("### Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Features", len(X.columns))
    with col3:
        st.metric("Positive Cases", int(y.sum()))
    with col4:
        st.metric("Negative Cases", int(len(y) - y.sum()))
    
    # Data Preview
    with st.expander("View Dataset Sample"):
        st.dataframe(df.head(10), use_container_width=True)
    
    # Statistics
    with st.expander("Statistical Summary"):
        st.dataframe(df.describe(), use_container_width=True)
    
    # Visualizations
    st.markdown("### Data Visualizations")
    
    viz_col1, viz_col2 = st.columns(2)
    
    with viz_col1:
        st.markdown("#### Target Distribution")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        y.value_counts().plot(kind='bar', color=['#667eea', '#764ba2'], ax=ax1)
        ax1.set_xlabel('Class')
        ax1.set_ylabel('Count')
        ax1.set_title(f'{target_col} Distribution')
        ax1.set_xticklabels(['Negative', 'Positive'], rotation=0)
        st.pyplot(fig1)
    
    with viz_col2:
        st.markdown("#### Feature Correlation Heatmap")
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        corr = df.corr()
        sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, ax=ax2)
        ax2.set_title('Feature Correlations')
        st.pyplot(fig2)
    
    # Model Training Section
    st.markdown("---")
    st.markdown("### Model Training and Evaluation")
    
    if train_button:
        with st.spinner('Training model... Please wait'):
            # Prepare data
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
                "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
                "SVM": SVC(probability=True, random_state=42),
                "KNN": KNeighborsClassifier(),
                "Naive Bayes": GaussianNB()
            }
            
            pipe = Pipeline([
                ("prep", preprocessor),
                ("model", models[model_name])
            ])
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]
            
            # Store in session state
            st.session_state['trained'] = True
            st.session_state['pipe'] = pipe
            st.session_state['y_test'] = y_test
            st.session_state['y_pred'] = y_pred
            st.session_state['y_prob'] = y_prob
            st.session_state['X_test'] = X_test
            st.session_state['X_train'] = X_train
            st.session_state['y_train'] = y_train
        
        st.success("Model trained successfully!")
    
    # Display results if trained
    if st.session_state.get('trained', False):
        y_test = st.session_state['y_test']
        y_pred = st.session_state['y_pred']
        y_prob = st.session_state['y_prob']
        X_test = st.session_state['X_test']
        pipe = st.session_state['pipe']
        
        st.markdown("### Model Performance Metrics")
        
        metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
        
        with metric_col1:
            acc = accuracy_score(y_test, y_pred)
            st.metric("Accuracy", f"{acc:.3f}", delta=f"{(acc-0.5):.3f}")
        with metric_col2:
            prec = precision_score(y_test, y_pred)
            st.metric("Precision", f"{prec:.3f}")
        with metric_col3:
            rec = recall_score(y_test, y_pred)
            st.metric("Recall", f"{rec:.3f}")
        with metric_col4:
            f1 = f1_score(y_test, y_pred)
            st.metric("F1-Score", f"{f1:.3f}")
        with metric_col5:
            roc = roc_auc_score(y_test, y_prob)
            st.metric("ROC-AUC", f"{roc:.3f}")
        
        # Confusion Matrix and ROC
        st.markdown("### Advanced Visualizations")
        
        vis_col1, vis_col2 = st.columns(2)
        
        with vis_col1:
            st.markdown("#### Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig3, ax3 = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Negative', 'Positive'],
                       yticklabels=['Negative', 'Positive'], ax=ax3)
            ax3.set_xlabel('Predicted')
            ax3.set_ylabel('Actual')
            ax3.set_title('Confusion Matrix')
            st.pyplot(fig3)
        
        with vis_col2:
            st.markdown("#### ROC Curve")
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            fig4, ax4 = plt.subplots(figsize=(6, 5))
            ax4.plot(fpr, tpr, color='#667eea', lw=2, 
                    label=f'ROC curve (AUC = {roc:.3f})')
            ax4.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
            ax4.set_xlim([0.0, 1.0])
            ax4.set_ylim([0.0, 1.05])
            ax4.set_xlabel('False Positive Rate')
            ax4.set_ylabel('True Positive Rate')
            ax4.set_title('ROC Curve')
            ax4.legend(loc="lower right")
            ax4.grid(alpha=0.3)
            st.pyplot(fig4)
        
        # SHAP Explainability
        st.markdown("### SHAP Explainability Analysis")
        
        with st.spinner('Generating SHAP explanations...'):
            try:
                X_test_trans = pipe.named_steps["prep"].transform(X_test)
                
                # Use TreeExplainer for tree-based models
                if isinstance(pipe.named_steps["model"], (RandomForestClassifier, DecisionTreeClassifier)):
                    explainer = shap.TreeExplainer(pipe.named_steps["model"])
                else:
                    explainer = shap.Explainer(pipe.named_steps["model"], X_test_trans)
                
                shap_values = explainer(X_test_trans)
                
                shap_col1, shap_col2 = st.columns(2)
                
                with shap_col1:
                    st.markdown("#### SHAP Summary Plot")
                    fig5 = plt.figure(figsize=(10, 6))
                    shap.summary_plot(shap_values, X_test_trans, 
                                    feature_names=X.columns, show=False)
                    st.pyplot(fig5)
                
                with shap_col2:
                    st.markdown("#### SHAP Feature Importance")
                    fig6 = plt.figure(figsize=(10, 6))
                    shap.summary_plot(shap_values, X_test_trans, 
                                    feature_names=X.columns, 
                                    plot_type="bar", show=False)
                    st.pyplot(fig6)
                
                st.success("SHAP analysis completed!")
                
            except Exception as e:
                st.warning(f"SHAP analysis failed: {e}")
        
        # Classification Report
        with st.expander("Detailed Classification Report"):
            report = classification_report(y_test, y_pred, 
                                          target_names=['Negative', 'Positive'],
                                          output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

# ===== PREDICTION PAGE =====
elif page == "Prediction":
    st.markdown("### Make Predictions")
    
    if not st.session_state.get('trained', False):
        st.warning("Please train a model first in the Analysis tab!")
    else:
        st.success("Model is ready for predictions!")
        
        st.markdown("#### Enter Feature Values:")
        
        # Create input fields
        input_data = {}
        cols = st.columns(3)
        
        for idx, col_name in enumerate(X.columns):
            with cols[idx % 3]:
                input_data[col_name] = st.number_input(
                    col_name,
                    value=float(X[col_name].median()),
                    step=0.1
                )
        
        if st.button("Predict", use_container_width=True):
            pipe = st.session_state['pipe']
            
            # Prepare input
            input_df = pd.DataFrame([input_data])
            
            # Predict
            prediction = pipe.predict(input_df)[0]
            probability = pipe.predict_proba(input_df)[0]
            
            st.markdown("---")
            st.markdown("### Prediction Results")
            
            result_col1, result_col2 = st.columns(2)
            
            with result_col1:
                if prediction == 1:
                    st.error(f"### Prediction: POSITIVE")
                    st.error(f"Risk Level: HIGH")
                else:
                    st.success(f"### Prediction: NEGATIVE")
                    st.success(f"Risk Level: LOW")
            
            with result_col2:
                st.metric("Negative Probability", f"{probability[0]:.1%}")
                st.metric("Positive Probability", f"{probability[1]:.1%}")
            
            # Probability visualization
            fig7, ax7 = plt.subplots(figsize=(8, 4))
            bars = ax7.barh(['Negative', 'Positive'], probability, 
                           color=['#10b981', '#ef4444'])
            ax7.set_xlim([0, 1])
            ax7.set_xlabel('Probability')
            ax7.set_title('Prediction Confidence')
            
            for bar, prob in zip(bars, probability):
                width = bar.get_width()
                ax7.text(width, bar.get_y() + bar.get_height()/2, 
                        f'{prob:.1%}', ha='left', va='center', 
                        fontweight='bold', fontsize=12)
            
            st.pyplot(fig7)
