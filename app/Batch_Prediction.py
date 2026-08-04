import streamlit as st
import pandas as pd
import sys
import os
from ui_utils import init_pipeline

sys.path.append(os.path.abspath('.'))
from src.predict import load_model, load_encoders, get_feature_list, predict_batch

def run():
    st.title("📂 Batch Prediction")
    st.markdown("Upload a CSV file containing store data to generate bulk sales forecasts.")
    st.markdown("---")

    # @st.cache_resource
    # def init_pipeline():
    #     model = load_model()
    #     return model, load_encoders(), get_feature_list(model)
        
    try:
        model, encoders, features = init_pipeline()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return

    uploaded_file = st.file_uploader("Upload CSV Data", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.write("Data Preview:")
            st.dataframe(df.head())
            
            if st.button("Run Batch Prediction"):
                with st.spinner("Processing rows and running predictions..."):
                    results_df = predict_batch(df, model, encoders, features)
                    
                st.success("Batch Prediction Complete!")
                
                display_cols = ['Store', 'Date', 'Predicted_Sales'] if 'Date' in results_df.columns else results_df.columns
                st.dataframe(results_df[display_cols].head(15))
                
                csv = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Predictions as CSV",
                    data=csv,
                    file_name='rossmann_predictions.csv',
                    mime='text/csv',
                )
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")