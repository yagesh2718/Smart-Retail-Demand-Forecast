import os
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

def load_data(filepath):
    df = pd.read_csv(filepath)
    drop_cols = ['Sales', 'Date', 'Customers']
    X = df.drop(columns=[col for col in drop_cols if col in df.columns])
    return X

def main():
    data_path = os.path.join('data', 'processed', 'engineered_data.csv')

    model_path = os.path.join('models', 'best_model.joblib')
    if not os.path.exists(model_path):
        model_path = os.path.join('models', 'tuned_xgboost.joblib')

    figures_dir = os.path.join('reports', 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    X = load_data(data_path)

    model = joblib.load(model_path)

    X_sample = X.sample(n=5000, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'shap_feature_importance.png'))
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Summary Plot (Impact Distribution)")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'shap_summary_plot.png'))
    plt.close()

    print(f"SHAP visualizations saved to {figures_dir}")

if __name__ == "__main__":
    main()