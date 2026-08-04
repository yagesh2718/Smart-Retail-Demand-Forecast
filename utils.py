# utils.py
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def create_date_features(df):
    """Shared date logic for both training and prediction."""
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Day'] = df['Date'].dt.day

    if 'DayOfWeek' not in df.columns:
        df['DayOfWeek'] = df['Date'].dt.dayofweek + 1

    df['Weekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 6 else 0).astype('int8')
    return df

def load_features_and_target(filepath):
    """Shared data loader for all model training scripts."""
    df = pd.read_csv(filepath)
    y = df['Sales']
    drop_cols = ['Sales', 'Date', 'Customers']
    X = df.drop(columns=[col for col in drop_cols if col in df.columns])
    return X, y

def calculate_metrics(y_true, y_pred):
    """Shared evaluation metrics."""
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return {'R2 Score': round(r2, 4), 'RMSE': round(rmse, 2), 'MAE': round(mae, 2)}