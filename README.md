# 🏪 Smart Retail Demand Forecasting Engine

## 📌 Project Overview

Smart Retail Demand Forecasting Engine is an end-to-end machine learning application that predicts daily sales for Rossmann drug stores using historical sales, promotional events, competition information, and calendar-based features.

The project processes more than **800,000 historical records**, performs data cleaning and feature engineering, trains multiple machine learning models, compares their performance, and deploys the best-performing model through an interactive **Streamlit** dashboard.

The application supports:
- 📈 Real-time sales prediction
- 📂 Batch prediction using CSV files
- 📊 Model comparison and analytics
- 🔍 SHAP-based model explainability

---

# 🏗️ Architecture

```text
                Raw Data
        (train.csv, store.csv)
                  │
                  ▼
        Data Preprocessing
     (Cleaning & Missing Values)
                  │
                  ▼
        Feature Engineering
 (Date & Business Feature Creation)
                  │
                  ▼
        Model Training & Evaluation
  ┌──────────────────────────────────┐
  │ Linear Regression                │
  │ Random Forest                    │
  │ XGBoost                          │
  │ LightGBM                         │
  │ CatBoost                         │
  └──────────────────────────────────┘
                  │
                  ▼
     Hyperparameter Tuning
     (TimeSeriesSplit + Random Search)
                  │
                  ▼
      Ensemble Model Evaluation
      (Voting & Stacking Regressors)
                  │
                  ▼
      Best Model Saved (.joblib)
                  │
                  ▼
         Streamlit Dashboard
    ┌───────────────────────────────┐
    │ Real-Time Forecast            │
    │ Batch Processing              │
    │ Analytics & SHAP              │
    └───────────────────────────────┘
```

---

# 📂 Folder Structure

```text
Smart-Retail-Demand-Forecasting/
│
├── app/
│   ├── Analytics.py
│   ├── Batch_Prediction.py
│   ├── Sales_Prediction.py
│   └── __init__.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── reports/
│   ├── figures/
│   └── metrics/
│
├── src/
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── tune.py
│   ├── ensemble.py
│   ├── validate.py
│   ├── explain.py
│   └── predict.py
│
├── requirements.txt
├── main.py
└── README.md
```

---

# 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Smart-Retail-Demand-Forecasting.git
cd Smart-Retail-Demand-Forecasting
```

### 2. Create a virtual environment

Using Conda

```bash
conda create -n retail_forecast python=3.10 -y
conda activate retail_forecast
```

or using venv

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run main.py
```

---

# 📊 Model Performance

Models were evaluated using a **chronological train-validation split** to preserve the temporal nature of the dataset.

| Model | R² Score | RMSE | MAE |
|------|---------:|---------:|---------:|
| Tuned XGBoost | **0.8379** | **1227.97** | **875.02** |
| Tuned LightGBM | 0.8305 | 1255.87 | 894.05 |
| Stacking Regressor | 0.8254 | 1274.63 | 914.44 |
| Voting Regressor | 0.8078 | 1337.27 | 945.01 |
| Random Forest | 0.6276 | 1861.35 | 1284.32 |

---

# 📸 Application Screenshots

## 🏠 Real-Time Sales Prediction

![Real-Time Forecast](reports/figures/single_store_prediction.png)

---

## 📂 Batch Prediction

![Batch Prediction](reports/figures/batch_processing.png)

---

## 📊 Analytics Dashboard

![Analytics Dashboard](reports/figures/analytics.png)

---

## 🔍 SHAP Explainability

[SHAP Feature Importance](reports/figures/shap_feature_importance.png)

![SHAP Summary Plot](reports/figures/shap_summary_plot.png)

---

# 🛠️ Tech Stack

### Programming Language
- Python

### Machine Learning
- XGBoost
- LightGBM
- CatBoost
- Random Forest
- Scikit-learn

### Data Processing
- Pandas
- NumPy

### Explainable AI
- SHAP

### Data Visualization
- Matplotlib
- Seaborn

### Frontend
- Streamlit

---

# ✨ Features

- End-to-end ML pipeline
- Data preprocessing and feature engineering
- Multiple regression model comparison
- Hyperparameter tuning using RandomizedSearchCV
- Time-series aware validation using TimeSeriesSplit
- Ensemble learning (Voting & Stacking)
- SHAP model explainability
- Real-time prediction interface
- Batch CSV prediction
- Interactive analytics dashboard

---

# 📄 License

This project is developed for educational and portfolio purposes.
