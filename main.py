import streamlit as st

st.set_page_config(
    page_title="Demand Forecaster Pro",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded"
)

from app import Sales_Prediction, Batch_Prediction, Analytics, Home

PAGES = {
    "Home": Home,
    "Real-Time Forecast": Sales_Prediction,
    "Batch Processing": Batch_Prediction,
    "Insights & Analytics": Analytics
}

def main():
    st.sidebar.title("Navigation")
    st.sidebar.markdown("---")

    selection = st.sidebar.radio("Menu:", list(PAGES.keys()))

    st.sidebar.markdown("---")
    st.sidebar.caption("Retail Demand Forecasting Engine v1.0")

    page = PAGES[selection]
    page.run()

if __name__ == "__main__":
    main()