import os
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from config import CLEANED_DATA_PATH, ENGINEERED_DATA_PATH, MODELS_DIR
from utils import create_date_features

def load_data(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    return df

def create_date_features(df):
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Day'] = df['Date'].dt.day

    if 'DayOfWeek' not in df.columns:
        df['DayOfWeek'] = df['Date'].dt.dayofweek + 1

    df['Weekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 6 else 0).astype('int8')
    return df

def create_business_features(df):
    df['CompetitionAgeMonths'] = 12 * (df['Year'] - df['CompetitionOpenSinceYear']) + (df['Month'] - df['CompetitionOpenSinceMonth'])
    df.loc[df['CompetitionOpenSinceYear'] == 0, 'CompetitionAgeMonths'] = 0
    df['CompetitionAgeMonths'] = df['CompetitionAgeMonths'].apply(lambda x: x if x > 0 else 0)

    df['PromoDurationMonths'] = 12 * (df['Year'] - df['Promo2SinceYear']) + (df['Week'] - df['Promo2SinceWeek']) / 4.0
    df.loc[df['Promo2SinceYear'] == 0, 'PromoDurationMonths'] = 0
    df['PromoDurationMonths'] = df['PromoDurationMonths'].apply(lambda x: x if x > 0 else 0)

    cols_to_drop = [
        'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear',
        'Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval'
    ]
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')

    return df

def encode_categorical_features(df):
    mappings = {}
    cols_to_encode = ['StateHoliday', 'StoreType', 'Assortment']
    
    for col in cols_to_encode:
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        
        mappings[col] = dict(zip(le.classes_, le.transform(le.classes_)))

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(mappings, os.path.join(MODELS_DIR, 'encoder_mappings.joblib'))
    
    return df

def main():
    df = load_data(CLEANED_DATA_PATH)
    df = create_date_features(df)
    df = create_business_features(df)
    df = encode_categorical_features(df)

    df = df.sort_values(by=['Date', 'Store']).reset_index(drop=True)
    df.to_csv(ENGINEERED_DATA_PATH, index=False)
    print(f"Engineered dataset saved to {ENGINEERED_DATA_PATH}")

if __name__ == "__main__":
    main()