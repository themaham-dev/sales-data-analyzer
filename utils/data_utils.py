# utils/data_utils.py
import pandas as pd

def load_and_clean(path_or_buffer):
    df = pd.read_csv(path_or_buffer)

    if 'Date' not in df.columns:
        raise ValueError("CSV must have a 'Date' column.")

    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date'])

    # ensure numeric columns exist
    for col in ['Units', 'Price', 'Cost']:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df['Sales'] = df['Units'] * df['Price']
    df['Profit'] = df['Units'] * (df['Price'] - df['Cost'])

    return df.reset_index(drop=True)

def aggregate_monthly(df):
    df2 = df.copy()
    df2['YearMonth'] = df2['Date'].dt.to_period('M').dt.to_timestamp()
    monthly = (
        df2.groupby('YearMonth')
        .agg({'Sales': 'sum', 'Profit': 'sum', 'Units': 'sum'})
        .reset_index()
        .sort_values('YearMonth')
    )
    return monthly
