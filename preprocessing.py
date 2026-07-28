"""
preprocessing.py
Handles data cleaning, feature engineering, scaling, and train-test split.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, fix types, and handle missing values."""
    print(f"\nNull values BEFORE cleaning:\n{df.isnull().sum()}")

    initial_shape = df.shape
    df = df.drop_duplicates()
    df = df.dropna()

    print(f"\nNull values AFTER cleaning:\n{df.isnull().sum()}")
    print(f"\nCleaning Summary:")
    print(f"  Rows before : {initial_shape[0]}")
    print(f"  Rows after  : {df.shape[0]}")
    print(f"  Removed     : {initial_shape[0] - df.shape[0]} rows")
    print("[INFO] Data Cleaned Successfully")

    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features useful for prediction."""
    df = df.copy()
    # Rooms per house age
    df["RoomsPerAge"] = df["AveRooms"] / df["HouseAge"].replace(0, np.nan).fillna(1)
    # Bedrooms ratio to total rooms
    df["BedroomRatio"] = df["AveBedrms"] / df["AveRooms"].replace(0, np.nan).fillna(1)
    # Income per occupant
    df["IncomePerOccupant"] = df["MedInc"] / df["AveOccup"].replace(0, np.nan).fillna(1)
    return df


def split_and_scale(df: pd.DataFrame, target: str = "MedHouseVal"):
    """
    Separate features/target, scale features, split into train/test.
    Returns X_train, X_test, y_train, y_test, scaler, feature_names.
    """
    # Separate numerical and categorical columns
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # Encode any categorical columns (none expected for California dataset)
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    feature_cols = [c for c in df.columns if c != target]
    X = df[feature_cols]
    y = df[target]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    print(f"\nTrain shape : {X_train.shape}")
    print(f"Test shape  : {X_test.shape}")
    print("[INFO] Features Scaled")

    return X_train, X_test, y_train, y_test, scaler, feature_cols
