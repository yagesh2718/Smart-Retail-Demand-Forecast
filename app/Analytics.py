import streamlit as st
import pandas as pd
import os
from config import METRICS_DIR, FIGURES_DIR

def run():
    st.title("📊 Project Analytics & Model Explainability")
    st.markdown("---")
    
    st.header("1. Model Comparison")
    metrics_path = os.path.join(METRICS_DIR, 'ensemble_comparison.csv')
    if os.path.exists(metrics_path):
        df_metrics = pd.read_csv(metrics_path)
        st.dataframe(df_metrics, use_container_width=True)
    else:
        st.warning("Model comparison data not found.")
        
    st.markdown("---")
    
    st.header("2. Model Explainability (SHAP)")
    st.markdown("Understand what drives the XGBoost model's predictions.")
    
    shap_importance = os.path.join(FIGURES_DIR, 'shap_feature_importance.png')
    shap_summary = os.path.join(FIGURES_DIR, 'shap_summary_plot.png')
    
    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(shap_importance):
            st.image(shap_importance, caption="Feature Importance (Magnitude of Impact)", use_container_width=True)
        else:
            st.warning("SHAP Importance plot missing.")
            
    with col2:
        if os.path.exists(shap_summary):
            st.image(shap_summary, caption="SHAP Summary Plot (Directional Impact)", use_container_width=True)
        else:
            st.warning("SHAP Summary plot missing.")
            
    st.markdown("---")

    st.header("3. Exploratory Data Analysis")
    eda_figures = {
        "Promotion Impact": '06_promotion_impact.png',
        "Sales Distribution": '02_sales_distribution.png',
        "Monthly Trends": '03_monthly_sales.png',
        "Store Type Performance": '05_store_type_sales.png',
        "Correlation Heatmap": '09_correlation_heatmap.png'
    }
    
    selected_eda = st.selectbox("Select a chart to view:", list(eda_figures.keys()))
    
    img_path = os.path.join(FIGURES_DIR, eda_figures[selected_eda])
    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)
    else:
        st.warning(f"Image {eda_figures[selected_eda]} not found. Run Phase 3 (EDA).")