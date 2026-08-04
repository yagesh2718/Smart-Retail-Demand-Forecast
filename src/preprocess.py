import os
import pandas as pd
import numpy as np
from config import RAW_TRAIN_PATH, RAW_STORE_PATH, CLEANED_DATA_PATH

def load_data(train_path, store_path):
    train_df = pd.read_csv(train_path, low_memory=False)
    store_df = pd.read_csv(store_path, low_memory=False)
    return train_df, store_df

def clean_data(train_df, store_df):
    df = pd.merge(train_df, store_df, on='Store', how='left')

    df.drop_duplicates(inplace=True)

    df['Date'] = pd.to_datetime(df['Date'])

    df['StateHoliday'] = df['StateHoliday'].astype(str).replace({'0.0': '0'})

    max_distance = df['CompetitionDistance'].max()
    df['CompetitionDistance'] = df['CompetitionDistance'].fillna(max_distance * 2)

    df['CompetitionOpenSinceMonth'] = df['CompetitionOpenSinceMonth'].fillna(0)
    df['CompetitionOpenSinceYear'] = df['CompetitionOpenSinceYear'].fillna(0)

    df['Promo2SinceWeek'] = df['Promo2SinceWeek'].fillna(0)
    df['Promo2SinceYear'] = df['Promo2SinceYear'].fillna(0)
    df['PromoInterval'] = df['PromoInterval'].fillna('None')

    initial_shape = df.shape[0]
    df = df[(df['Open'] != 0) & (df['Sales'] > 0)]
    dropped_rows = initial_shape - df.shape[0]
    print(f"Removed {dropped_rows} rows.")

    df['Store'] = df['Store'].astype('int32')
    df['DayOfWeek'] = df['DayOfWeek'].astype('int8')
    df['Sales'] = df['Sales'].astype('int32')
    df['Customers'] = df['Customers'].astype('int32')
    df['Open'] = df['Open'].astype('int8')
    df['Promo'] = df['Promo'].astype('int8')
    df['SchoolHoliday'] = df['SchoolHoliday'].astype('int8')
    df['Promo2'] = df['Promo2'].astype('int8')

    return df

def main():
    os.makedirs(os.path.dirname(CLEANED_DATA_PATH), exist_ok=True)

    train_df, store_df = load_data(RAW_TRAIN_PATH, RAW_STORE_PATH)
    cleaned_df = clean_data(train_df, store_df)

    cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"Cleaned dataset saved to {CLEANED_DATA_PATH}")

if __name__ == "__main__":
    main()