import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import RAW_STORE_PATH, CLEANED_DATA_PATH, FIGURES_DIR

def load_data():
    store_raw = pd.read_csv(RAW_STORE_PATH)
    df_clean = pd.read_csv(CLEANED_DATA_PATH)
    df_clean['Date'] = pd.to_datetime(df_clean['Date'])
    df_clean['Month'] = df_clean['Date'].dt.month
    return store_raw, df_clean

def plot_missing_values(store_df, save_dir):
    plt.figure(figsize=(10, 6))
    missing_counts = store_df.isnull().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    sns.barplot(x=missing_counts.values, y=missing_counts.index, palette='viridis')
    plt.title('Missing Values in Raw Store Dataset')
    plt.xlabel('Number of Missing Values')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '01_missing_values.png'))
    plt.close()

def plot_sales_distribution(df, save_dir):
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Sales'], bins=50, kde=True, color='blue')
    plt.title('Distribution of Sales (Stores Open & Sales > 0)')
    plt.xlabel('Sales')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '02_sales_distribution.png'))
    plt.close()

def plot_monthly_sales(df, save_dir):
    plt.figure(figsize=(10, 6))
    monthly_sales = df.groupby('Month')['Sales'].mean().reset_index()
    sns.barplot(x='Month', y='Sales', data=monthly_sales, palette='coolwarm')
    plt.title('Average Sales by Month')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '03_monthly_sales.png'))
    plt.close()

def plot_weekly_sales(df, save_dir):
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='DayOfWeek', y='Sales', data=df, palette='Set2')
    plt.title('Sales Distribution by Day of the Week')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '04_weekly_sales.png'))
    plt.close()

def plot_store_type(df, save_dir):
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='StoreType', y='Sales', data=df, order=['a', 'b', 'c', 'd'], palette='Set1')
    plt.title('Sales Distribution by Store Type')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '05_store_type_sales.png'))
    plt.close()

def plot_promo_impact(df, save_dir):
    plt.figure(figsize=(8, 6))
    sns.violinplot(x='Promo', y='Sales', data=df, palette='pastel')
    plt.title('Impact of Promotions on Sales')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '06_promotion_impact.png'))
    plt.close()

def plot_holiday_impact(df, save_dir):
    plt.figure(figsize=(8, 6))
    sns.barplot(x='StateHoliday', y='Sales', data=df, palette='Dark2')
    plt.title('Average Sales by State Holiday')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '07_holiday_impact.png'))
    plt.close()

def plot_competition_distance(df, save_dir):
    plt.figure(figsize=(10, 6))

    sample_df = df.sample(n=10000, random_state=42)

    sns.scatterplot(x='CompetitionDistance', y='Sales', data=sample_df, alpha=0.3, color='purple')
    plt.title('Competition Distance vs Sales (Sampled)')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '08_competition_distance.png'))
    plt.close()

def plot_correlation_heatmap(df, save_dir):
    plt.figure(figsize=(12, 8))

    numeric_df = df.select_dtypes(include=['number'])
    corr = numeric_df.corr()

    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', cbar=True, square=True)
    plt.title('Correlation Heatmap of Numerical Features')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '09_correlation_heatmap.png'))
    plt.close()

def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    store_raw, df_clean = load_data()

    plot_missing_values(store_raw, FIGURES_DIR)
    plot_sales_distribution(df_clean, FIGURES_DIR)
    plot_monthly_sales(df_clean, FIGURES_DIR)
    plot_weekly_sales(df_clean, FIGURES_DIR)
    plot_store_type(df_clean, FIGURES_DIR)
    plot_promo_impact(df_clean, FIGURES_DIR)
    plot_holiday_impact(df_clean, FIGURES_DIR)
    plot_competition_distance(df_clean, FIGURES_DIR)
    plot_correlation_heatmap(df_clean, FIGURES_DIR)

    print(f"EDA completed. Visualizations saved to: {FIGURES_DIR}")

if __name__ == "__main__":
    main()