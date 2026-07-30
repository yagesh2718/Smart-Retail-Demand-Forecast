import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone

def load_data(filepath):
    df = pd.read_csv(filepath)
    y = df['Sales']
    drop_cols = ['Sales', 'Date', 'Customers']
    X = df.drop(columns=[col for col in drop_cols if col in df.columns])
    return X, y

def main():
    data_path = os.path.join('data', 'processed', 'engineered_data.csv')
    model_path = os.path.join('models', 'best_model.joblib')
    metrics_dir = os.path.join('reports', 'metrics')

    os.makedirs(metrics_dir, exist_ok=True)

    X, y = load_data(data_path)

    best_model = joblib.load(model_path)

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

        r2 = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)

        results.append({
            'Fold': f"Fold {fold}",
            'R2 Score': r2,
            'RMSE': rmse,
            'MAE': mae
        })

        print(f"Fold {fold}: R²={r2:.4f}, RMSE={rmse:.2f}, MAE={mae:.2f}")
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

    output_path = os.path.join(metrics_dir, 'final_validation_metrics.csv')
    final_df.to_csv(output_path, index=False)

    print("\nValidation Results:")
    print(final_df.to_string(index=False))
    print(f"\nMetrics saved to {output_path}")

if __name__ == "__main__":
    main()