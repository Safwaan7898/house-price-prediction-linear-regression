"""
load_data.py
Loads the California Housing Dataset from scikit-learn and displays basic info.
"""

import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_dataset() -> pd.DataFrame:
    """Fetch California Housing dataset and return as a DataFrame."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame  # includes target column 'MedHouseVal'

    print("[INFO] Dataset Loaded")
    print(f"\nDataset Shape     : {df.shape}")
    print(f"Column Names      : {list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nFirst 5 Rows:\n{df.head()}")
    print(f"\nDataset Info:")
    df.info()
    print(f"\nSummary Statistics:\n{df.describe()}")

    return df
