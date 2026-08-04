import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone
from config import ENGINEERED_DATA_PATH, BEST_MODEL_PATH, METRICS_DIR
from utils import load_features_and_target, calculate_metrics
from config import ENGINEERED_DATA_PATH, BEST_MODEL_PATH, METRICS_DIR

# def load_data(filepath):
#     df = pd.read_csv(filepath)
#     y = df['Sales']
#     drop_cols = ['Sales', 'Date', 'Customers']
#     X = df.drop(columns=[col for col in drop_cols if col in df.columns])
#     return X, y

def main():
    os.makedirs(METRICS_DIR, exist_ok=True)
    X, y = load_features_and_target(ENGINEERED_DATA_PATH)
    best_model = joblib.load(BEST_MODEL_PATH)
    base_model = clone(best_model)
    tscv = TimeSeriesSplit(n_splits=5)

    results = []
    fold = 1

    for train_index, test_index in tscv.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        model = clone(base_model)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        metrics = calculate_metrics(y_test, preds)
        metrics['Fold'] = f"Fold {fold}"
        
        metrics = {'Fold': metrics['Fold'], **{k: v for k, v in metrics.items() if k != 'Fold'}}
        results.append(metrics)

        print(f"Fold {fold}: R²={metrics['R2 Score']:.4f}, RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f}")
        fold += 1

    r2_scores = [r['R2 Score'] for r in results]
    rmse_scores = [r['RMSE'] for r in results]
    mae_scores = [r['MAE'] for r in results]

    summary = {
        'Fold': ['Mean', 'Std Dev'],
        'R2 Score': [np.mean(r2_scores), np.std(r2_scores)],
        'RMSE': [np.mean(rmse_scores), np.std(rmse_scores)],
        'MAE': [np.mean(mae_scores), np.std(mae_scores)]
    }

    results_df = pd.DataFrame(results)
    summary_df = pd.DataFrame(summary)

    final_df = pd.concat([results_df, summary_df], ignore_index=True)

    final_df['R2 Score'] = final_df['R2 Score'].round(4)
    final_df['RMSE'] = final_df['RMSE'].round(2)
    final_df['MAE'] = final_df['MAE'].round(2)

    output_path = os.path.join(METRICS_DIR, 'final_validation_metrics.csv')
    final_df.to_csv(output_path, index=False)

    print("\nValidation Results:")
    print(final_df.to_string(index=False))
    print(f"\nMetrics saved to {output_path}")

if __name__ == "__main__":
    main()