import os
import ast
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, VotingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from config import ENGINEERED_DATA_PATH, METRICS_DIR, MODELS_DIR, BEST_MODEL_PATH
from utils import load_features_and_target, calculate_metrics
from config import ENGINEERED_DATA_PATH, METRICS_DIR, MODELS_DIR, BEST_MODEL_PATH

# def load_data(filepath):
#     df = pd.read_csv(filepath)
#     y = df['Sales']
#     drop_cols = ['Sales', 'Date', 'Customers']
#     X = df.drop(columns=[col for col in drop_cols if col in df.columns])
#     return X, y

def load_tuned_params(filepath):
    xgb_params = {}
    lgb_params = {}

    if os.path.exists(filepath):
        df_params = pd.read_csv(filepath)
        for _, row in df_params.iterrows():
            model_name = row['Model']
            params_str = row['Best Parameters']
            params = ast.literal_eval(params_str)
            if model_name == 'XGBoost':
                xgb_params = params
            elif model_name == 'LightGBM':
                lgb_params = params
    else:
        print("tuning_results.csv not found. Using default parameters.")

    return xgb_params, lgb_params

def evaluate_model(name, model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    metrics = calculate_metrics(y_val, preds)
    metrics['Model'] = name

    print(f"{name}: R²={metrics['R2 Score']:.4f}, RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f}")

    return metrics, model

def main():
    params_path = os.path.join(METRICS_DIR, 'tuning_results.csv')

    X, y = load_features_and_target(ENGINEERED_DATA_PATH)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)

    xgb_params, lgb_params = load_tuned_params(params_path)

    xgb = XGBRegressor(**xgb_params, random_state=42, n_jobs=-1)
    lgb = LGBMRegressor(**lgb_params, random_state=42, n_jobs=-1, verbose=-1)
    rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)

    estimators = [('xgb', xgb), ('lgb', lgb), ('rf', rf)]

    voting_reg = VotingRegressor(estimators=estimators)
    stacking_reg = StackingRegressor(
        estimators=estimators,
        final_estimator=LinearRegression(),
        cv=3,
        n_jobs=1
    )

    models_to_evaluate = {
        'Tuned XGBoost': xgb,
        'Tuned LightGBM': lgb,
        'Baseline Random Forest': rf,
        'Voting Regressor': voting_reg,
        'Stacking Regressor': stacking_reg
    }

    results = []
    trained_models = {}

    for name, model in models_to_evaluate.items():
        metrics, fitted_model = evaluate_model(name, model, X_train, y_train, X_val, y_val)
        results.append(metrics)
        trained_models[name] = fitted_model

    results_df = pd.DataFrame(results).sort_values(by='R2 Score', ascending=False).reset_index(drop=True)

    output_path = os.path.join(METRICS_DIR, 'ensemble_comparison.csv')
    results_df.to_csv(output_path, index=False)

    print("\nModel Comparison:")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]['Model']
    print(f"\nBest Model: {best_model_name}")

    best_model = trained_models[best_model_name]
    best_model.fit(X, y)

    best_model.fit(X, y)
    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"Model saved to {BEST_MODEL_PATH}")

if __name__ == "__main__":
    main()