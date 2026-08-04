import os
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from config import ENGINEERED_DATA_PATH, BEST_MODEL_PATH, FIGURES_DIR, MODELS_DIR
from utils import load_features_and_target
from config import ENGINEERED_DATA_PATH, BEST_MODEL_PATH, FIGURES_DIR, MODELS_DIR

# def load_data(filepath):
#     df = pd.read_csv(filepath)
#     drop_cols = ['Sales', 'Date', 'Customers']
#     X = df.drop(columns=[col for col in drop_cols if col in df.columns])
#     return X

def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    model_path = BEST_MODEL_PATH
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, 'tuned_xgboost.joblib')

    X, _ = load_features_and_target(ENGINEERED_DATA_PATH)

    model = joblib.load(model_path)

    X_sample = X.sample(n=5000, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'shap_feature_importance.png'))
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Summary Plot (Impact Distribution)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'shap_summary_plot.png'))
    plt.close()

    print(f"SHAP visualizations saved to {FIGURES_DIR}")

if __name__ == "__main__":
    main()