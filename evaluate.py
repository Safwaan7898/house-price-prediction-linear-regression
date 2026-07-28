"""
evaluate.py
Computes and prints regression evaluation metrics.
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression


def evaluate_model(model: LinearRegression, X_test: np.ndarray, y_test) -> dict:
    """Return and print MSE, RMSE, MAE, R² for the test set."""
    y_pred = model.predict(X_test)

    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    print("\n" + "=" * 40)
    print("   Linear Regression Results")
    print("=" * 40)
    print(f"  MSE    : {mse:.4f}")
    print(f"  RMSE   : {rmse:.4f}")
    print(f"  MAE    : {mae:.4f}")
    print(f"  R²     : {r2:.4f}")
    print("=" * 40)
    print("[INFO] Evaluation Completed")

    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "y_pred": y_pred}
