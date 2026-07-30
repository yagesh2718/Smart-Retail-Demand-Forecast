import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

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
    le = LabelEncoder()

    df['StateHoliday'] = df['StateHoliday'].astype(str)
    df['StateHoliday'] = le.fit_transform(df['StateHoliday'])

    df['StoreType'] = df['StoreType'].astype(str)
    df['StoreType'] = le.fit_transform(df['StoreType'])

    df['Assortment'] = df['Assortment'].astype(str)
    df['Assortment'] = le.fit_transform(df['Assortment'])

    return df

def main():
    input_path = os.path.join('data', 'processed', 'cleaned_data.csv')
    output_path = os.path.join('data', 'processed', 'engineered_data.csv')

    df = load_data(input_path)
    df = create_date_features(df)
    df = create_business_features(df)
    df = encode_categorical_features(df)

    df = df.sort_values(by=['Date', 'Store']).reset_index(drop=True)

    df.to_csv(output_path, index=False)

    print(f"Engineered dataset saved to {output_path}")

if __name__ == "__main__":
    main()