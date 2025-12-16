import pandas as pd
from .config import RAW_DATA, PROCESSED_DATA, FEATURE_COLS, TARGET_COL

def main():
    df = pd.read_csv(RAW_DATA, sep=';')

    if 'id' in df.columns:
        df = df.drop(columns=['id'])

    df['age'] = (df['age'] / 365).round(1)
    df = df[(df['ap_hi'] > 50) & (df['ap_hi'] < 260)]
    df = df[(df['ap_lo'] > 30) & (df['ap_lo'] < 200)]
    df = df[df['ap_hi'] >= df['ap_lo']]

    df['bmi'] = df['weight'] / (df['height'] / 100)**2

    df.to_csv(PROCESSED_DATA, index=False)
    print("Saved processed data:", PROCESSED_DATA)

if __name__ == "__main__":
    main()
