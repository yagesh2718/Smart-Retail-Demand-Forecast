import streamlit as st
import pandas as pd
import os

def run():
    st.title("🏪 Rossmann Store Sales Prediction")
    st.markdown("---")
    
    st.header("Project Overview")
    st.markdown("""
    Welcome to the Smart Retail Demand Forecasting dashboard. 
    This application predicts the daily sales for Rossmann drug stores across Europe.
    
    By forecasting daily sales up to 6 weeks in advance, store managers can:
    * **Optimize staff scheduling** to match customer footfall.
    * **Improve inventory management** by anticipating demand spikes.
    * **Measure promotional impact** to maximize revenue.
    """)
    
    st.header("Dataset Summary")
    data_path = os.path.join('data', 'processed', 'engineered_data.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path, nrows=1000)
        st.write(f"Previewing dataset containing {df.shape[1]} engineered features:")
        st.dataframe(df.head())
    else:
        st.warning("Data file not found. Ensure the pipeline has been run.")
        
    st.header("Model Performance (Final Validation)")
    metrics_path = os.path.join('reports', 'metrics', 'final_validation_metrics.csv')
    if os.path.exists(metrics_path):
        metrics_df = pd.read_csv(metrics_path)
        st.dataframe(metrics_df, use_container_width=True)
        
        if 'Mean' in metrics_df['Fold'].values:
            mean_row = metrics_df[metrics_df['Fold'] == 'Mean'].iloc[0]
            col1, col2, col3 = st.columns(3)
            col1.metric("Average R² Score", f"{mean_row['R2 Score']:.4f}")
            col2.metric("Average RMSE", f"€{mean_row['RMSE']:.2f}")
            col3.metric("Average MAE", f"€{mean_row['MAE']:.2f}")
    else:
        st.warning("Metrics file not found. Please run the validation script.")