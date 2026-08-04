# ui_utils.py
import streamlit as st
from src.predict import load_model, load_encoders, get_feature_list

@st.cache_resource
def init_pipeline():
    """Loads the model, encoders, and features once and caches them in RAM."""
    model = load_model()
    encoders = load_encoders()
    features = get_feature_list(model)
    return model, encoders, features