import os
import pandas as pd
import numpy as np
import joblib
from config import BEST_MODEL_PATH, MODELS_DIR, ENGINEERED_DATA_PATH
from utils import create_date_features

def load_model(model_path=None):
    if model_path is None:
        model_path = BEST_MODEL_PATH
        if not os.path.exists(model_path):
            model_path = os.path.join(MODELS_DIR, 'tuned_xgboost.joblib')
    return joblib.load(model_path)

def load_encoders():
    encoders_path = os.path.join(MODELS_DIR, 'encoder_mappings.joblib')
    if os.path.exists(encoders_path):
        return joblib.load(encoders_path)
    else:
        raise FileNotFoundError(f"Mappings not found at {encoders_path}. Run feature_engineering.py first.")

def get_feature_list(model):
    if hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    else:
        return [
            'Store', 'DayOfWeek', 'Open', 'Promo', 'StateHoliday', 'SchoolHoliday',
            'StoreType', 'Assortment', 'CompetitionDistance', 'Promo2',
            'Year', 'Month', 'Week', 'Day', 'Weekend',
            'CompetitionAgeMonths', 'PromoDurationMonths'
        ]

def preprocess_input(df, encoders, expected_features):
    df_processed = df.copy()

    if 'Date' in df_processed.columns:
        df_processed['Date'] = pd.to_datetime(df_processed['Date'])
        df_processed = create_date_features(df_processed)

    for col, mapping in encoders.items():
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].astype(str).map(mapping).fillna(0).astype(int)

    for col in expected_features:
        if col not in df_processed.columns:
            df_processed[col] = 0

    return df_processed[expected_features]

def predict_single(input_data, model, encoders=None, features=None):
    if encoders is None:
        encoders = load_encoders()
    if features is None:
        features = get_feature_list(model)

    df = pd.DataFrame([input_data])
    X = preprocess_input(df, encoders, features)

    prediction = model.predict(X)[0]
    return max(0, float(prediction))

def predict_batch(data, model, encoders=None, features=None):
    if isinstance(data, str):
        df = pd.read_csv(data)
    else:
        df = data.copy()

    if encoders is None:
        encoders = load_encoders()
    if features is None:
        features = get_feature_list(model)

    X = preprocess_input(df, encoders, features)

    predictions = model.predict(X)

    df['Predicted_Sales'] = np.maximum(0, predictions).round(2)
    return df

if __name__ == "__main__":
    model = load_model()
    encoders = load_encoders()
    features = get_feature_list(model)

    sample_input = {
        'Store': 1,
        'Date': '2015-07-31',
        'DayOfWeek': 5,
        'Open': 1,
        'Promo': 1,
        'StateHoliday': '0',
        'SchoolHoliday': 1,
        'StoreType': 'c',
        'Assortment': 'a',
        'CompetitionDistance': 1270.0,
        'Promo2': 0,
        'CompetitionAgeMonths': 82.0,
        'PromoDurationMonths': 0.0
    }

    single_pred = predict_single(sample_input, model, encoders, features)
    print(f"Predicted Sales: {single_pred:.2f}")

    data_path = os.path.join('data', 'processed', 'engineered_data.csv')
    if os.path.exists(ENGINEERED_DATA_PATH):
        test_df = pd.read_csv(ENGINEERED_DATA_PATH, nrows=5)
        batch_results = predict_batch(test_df, model, encoders, features)
        print(batch_results[['Store', 'Date' if 'Date' in batch_results.columns else 'Year', 'Predicted_Sales']])