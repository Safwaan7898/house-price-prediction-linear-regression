"""
main.py
Entry point - orchestrates the full House Price Prediction pipeline.
Run: python src/main.py
"""

import os
import joblib

from load_data import load_dataset
from preprocessing import clean_data, engineer_features, split_and_scale
from eda import run_eda
from train import train_model
from evaluate import evaluate_model
from visualization import run_visualizations

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "linear_regression_model.pkl")


def main():
    print("=" * 50)
    print("   House Price Prediction - California Dataset")
    print("=" * 50)

    # Step 1 - Load
    df = load_dataset()

    # Step 2 - Clean
    df = clean_data(df)

    # Step 3 - EDA
    run_eda(df)

    # Step 4 - Feature Engineering + Scaling + Split
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(df)

    # Step 5 - Train
    model = train_model(X_train, y_train, feature_names)

    # Step 6 - Evaluate
    results = evaluate_model(model, X_test, y_test)

    # Step 7 - Visualizations
    run_visualizations(model, y_test, results["y_pred"], feature_names)

    # Step 8 - Save model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "features": feature_names}, MODEL_PATH)
    print(f"[INFO] Model Saved Successfully -> {MODEL_PATH}")

    print("\n" + "=" * 50)
    print("       PROJECT COMPLETED SUCCESSFULLY")
    print("=" * 50)


if __name__ == "__main__":
    main()
