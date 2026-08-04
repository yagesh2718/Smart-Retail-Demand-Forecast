import streamlit as st
from datetime import date
import sys
import os
from ui_utils import init_pipeline

sys.path.append(os.path.abspath('.'))
from src.predict import load_model, load_encoders, get_feature_list, predict_single

def run():
    st.title("🎯 Single Store Sales Prediction")
    st.markdown("Adjust the store parameters below to generate a real-time sales forecast.")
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

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Temporal Variables")
            store_id = st.number_input("Store ID", min_value=1, max_value=1115, value=1)
            pred_date = st.date_input("Prediction Date", value=date(2015, 8, 1))
            is_open = st.selectbox("Store Status", options=[1, 0], format_func=lambda x: "Open" if x==1 else "Closed")
            promo = st.selectbox("Daily Promo Active?", options=[1, 0], format_func=lambda x: "Yes" if x==1 else "No")
            state_holiday = st.selectbox("State Holiday", options=['0', 'a', 'b', 'c'], format_func=lambda x: "None" if x=='0' else f"Holiday Type {x}")
            school_holiday = st.selectbox("School Holiday", options=[1, 0], format_func=lambda x: "Yes" if x==1 else "No")

        with col2:
            st.subheader("Store & Competitor Metadata")
            store_type = st.selectbox("Store Type", options=['a', 'b', 'c', 'd'])
            assortment = st.selectbox("Assortment Level", options=['a', 'b', 'c'])
            promo2 = st.selectbox("Participates in Promo2 (Continuous)?", options=[1, 0], format_func=lambda x: "Yes" if x==1 else "No")
            comp_distance = st.number_input("Competition Distance (meters)", min_value=0.0, value=1200.0, step=50.0)
            comp_age = st.number_input("Competition Age (Months)", min_value=0.0, value=24.0, step=1.0)
            promo_duration = st.number_input("Promo2 Duration (Months)", min_value=0.0, value=0.0, step=1.0)
            
        submit_button = st.form_submit_button(label="Predict Sales 🚀")

    if submit_button:
        if is_open == 0:
            st.warning("Store is closed. Predicted Sales: **€0.00**")
        else:
            input_data = {
                'Store': store_id,
                'Date': str(pred_date),
                'Open': is_open,
                'Promo': promo,
                'StateHoliday': state_holiday,
                'SchoolHoliday': school_holiday,
                'StoreType': store_type,
                'Assortment': assortment,
                'Promo2': promo2,
                'CompetitionDistance': comp_distance,
                'CompetitionAgeMonths': comp_age,
                'PromoDurationMonths': promo_duration
            }
            
            with st.spinner('Calculating forecast...'):
                prediction = predict_single(input_data, model, encoders, features)
            
            st.success("Forecast generated successfully!")
            st.metric(label=f"Predicted Sales for Store {store_id} on {pred_date}", value=f"€{prediction:,.2f}")