import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

def load_data(filepath):
    df = pd.read_csv(filepath)

    y = df['Sales']

    drop_cols = ['Sales', 'Date', 'Customers']
    X = df.drop(columns=[col for col in drop_cols if col in df.columns])

    return X, y

def get_models():
    models = {
        'Linear Regression': LinearRegression(),
        'LightGBM': LGBMRegressor(
            n_estimators=100, max_depth=8, learning_rate=0.1, n_jobs=-1, random_state=42, verbose=-1
        ),
        'CatBoost': CatBoostRegressor(
            iterations=100, depth=8, learning_rate=0.1, random_seed=42, verbose=0
        ),
        'XGBoost': XGBRegressor(
            n_estimators=100, max_depth=8, learning_rate=0.1, n_jobs=-1, random_state=42
        ),
        'Random Forest': RandomForestRegressor(
            n_estimators=100, max_depth=15, n_jobs=-1, random_state=42
        )
    }
    return models

def evaluate_models_chronological(X, y, models):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)

        preds = model.predict(X_val)

        r2 = r2_score(y_val, preds)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        mae = mean_absolute_error(y_val, preds)

        results.append({
            'Model': name,
            'R2 Score': round(r2, 4),
            'RMSE': round(rmse, 2),
            'MAE': round(mae, 2)
        })

        print(f"{name}: R²={r2:.4f}, RMSE={rmse:.2f}, MAE={mae:.2f}")

        model.fit(X, y)
        model_filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, os.path.join('models', model_filename))

    return pd.DataFrame(results)

def main():
    input_path = os.path.join('data', 'processed', 'engineered_data.csv')
    metrics_dir = os.path.join('reports', 'metrics')
    models_dir = 'models'

    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    X, y = load_data(input_path)
    models = get_models()

    comparison_df = evaluate_models_chronological(X, y, models)

    comparison_df = comparison_df.sort_values(
        by='R2 Score', ascending=False
    ).reset_index(drop=True)

    output_path = os.path.join(metrics_dir, 'model_comparison.csv')
    comparison_df.to_csv(output_path, index=False)

    print("\nModel Comparison:")
    print(comparison_df.to_string(index=False))
    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    main()