import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, train_test_split
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from config import ENGINEERED_DATA_PATH, METRICS_DIR, MODELS_DIR
from utils import load_features_and_target
from config import ENGINEERED_DATA_PATH, METRICS_DIR, MODELS_DIR

# def load_data(filepath):
#     df = pd.read_csv(filepath)

#     y = df['Sales']
#     drop_cols = ['Sales', 'Date', 'Customers']
#     X = df.drop(columns=[col for col in drop_cols if col in df.columns])

#     return X, y

def get_param_grids():
    xgboost_grid = {
        'n_estimators': [100, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [6, 8, 10, 12],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0]
    }

    lightgbm_grid = {
        'n_estimators': [100, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'num_leaves': [31, 63, 127, 255],
        'max_depth': [6, 8, 10, -1],
        'feature_fraction': [0.7, 0.8, 0.9, 1.0]
    }

    return xgboost_grid, lightgbm_grid

def tune_models(X, y, xgb_grid, lgb_grid):
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, shuffle=False)

    tune_size = min(200000, len(X_train))
    X_tune = X_train.tail(tune_size)
    y_tune = y_train.tail(tune_size)

    tscv = TimeSeriesSplit(n_splits=3)

    models_to_tune = {
        'XGBoost': (XGBRegressor(random_state=42, n_jobs=-1), xgb_grid),
        'LightGBM': (LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1), lgb_grid)
    }

    results = []

    for name, (base_model, param_grid) in models_to_tune.items():
        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_grid,
            n_iter=10,
            scoring='neg_root_mean_squared_error',
            cv=tscv,
            random_state=42,
            n_jobs=1,
            verbose=2
        )

        search.fit(X_tune, y_tune)

        best_params = search.best_params_
        best_rmse = -search.best_score_

        print(f"\n{name}")
        print(f"Best Parameters: {best_params}")
        print(f"Best CV RMSE: {best_rmse:.2f}")

        results.append({
            'Model': name,
            'Best CV RMSE': round(best_rmse, 2),
            'Best Parameters': str(best_params)
        })

        best_model = search.best_estimator_
        best_model.fit(X, y)

        model_filename = f"tuned_{name.lower()}.joblib"
        joblib.dump(best_model, os.path.join('models', model_filename))

    return pd.DataFrame(results)

def main():
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    X, y = load_features_and_target(ENGINEERED_DATA_PATH)
    xgb_grid, lgb_grid = get_param_grids()

    results_df = tune_models(X, y, xgb_grid, lgb_grid)

    output_path = os.path.join(METRICS_DIR, 'tuning_results.csv')
    results_df.to_csv(output_path, index=False)

    print("\nTuning Summary:")
    print(results_df[['Model', 'Best CV RMSE']].to_string(index=False))
    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    main()