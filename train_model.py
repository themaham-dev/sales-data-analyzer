# train_model.py
import pandas as pd
import joblib
from utils.data_utils import load_and_clean, aggregate_monthly
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import os

def create_lag_features(monthly, lags=3):
    df = monthly.copy()
    for lag in range(1, lags + 1):
        df[f'lag_{lag}'] = df['Sales'].shift(lag)
    df = df.dropna().reset_index(drop=True)
    return df

def train_and_save(csv_path, model_path='model/sales_model.pkl'):
    df = load_and_clean(csv_path)
    monthly = aggregate_monthly(df)
    lagged = create_lag_features(monthly, lags=3)

    # detect available lag columns automatically
    lag_cols = [c for c in lagged.columns if c.startswith('lag_')]
    if not lag_cols:
        raise ValueError(
            "No lag features created. Add more months of data (≥ 4 months) to train with lag = 3."
        )

    X = lagged[lag_cols]
    y = lagged['Sales']

    # handle small datasets gracefully
    if len(X) < 2:
        print("⚠️  Not enough data to split; training on all data.")
        model = LinearRegression()
        model.fit(X, y)
        preds = model.predict(X)
        mae = 0.0
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        model = LinearRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)

    print(f"Model MAE: {mae:.2f}")

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"✅ Saved model to {model_path}")

if __name__ == '__main__':
    train_and_save('data/sample_sales.csv')
