"""
train.py
Trains a Linear Regression model and displays coefficients.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression


def train_model(X_train: np.ndarray, y_train, feature_names: list) -> LinearRegression:
    """Fit Linear Regression and display model parameters."""
    print("\n[INFO] Training Started")

    model = LinearRegression()
    model.fit(X_train, y_train)

    print("[INFO] Model Trained Successfully")
    print(f"\n  Intercept : {model.intercept_:.4f}")

    coef_df = (
        pd.DataFrame({"Feature": feature_names, "Coefficient": model.coef_})
        .reindex(pd.Series(np.abs(model.coef_)).sort_values(ascending=False).index)
        .reset_index(drop=True)
    )
    print(f"\nFeature Importance (by |coefficient|):\n{coef_df.to_string(index=False)}")

    return model
