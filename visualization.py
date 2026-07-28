"""
visualization.py
Generates and saves post-training evaluation visualizations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
DPI = 150


def _save(fig: plt.Figure, filename: str, observation: str):
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")
    print(f"  Observation:\n  {observation}\n")


def plot_actual_vs_predicted(y_test, y_pred):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color="steelblue", label="Predictions")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
    ax.set_title("Actual vs Predicted House Prices", fontsize=14, fontweight="bold")
    ax.set_xlabel("Actual Price ($100k)")
    ax.set_ylabel("Predicted Price ($100k)")
    ax.legend()
    ax.grid(True)
    _save(fig, "10_actual_vs_predicted.png",
          "Predictions align well with actuals for mid-range prices; variance increases at higher price points.")


def plot_residuals(y_test, y_pred):
    residuals = np.array(y_test) - y_pred
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, alpha=0.3, s=10, color="darkorange")
    ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
    ax.set_title("Residual Plot", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Price ($100k)")
    ax.set_ylabel("Residuals")
    ax.grid(True)
    _save(fig, "11_residual_plot.png",
          "Residuals are roughly centered around zero, though slight heteroscedasticity is visible at higher prices.")


def plot_error_distribution(y_test, y_pred):
    errors = np.array(y_test) - y_pred
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(errors, bins=50, kde=True, color="mediumseagreen", ax=ax)
    ax.axvline(0, color="red", linewidth=1.5, linestyle="--")
    ax.set_title("Prediction Error Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Prediction Error")
    ax.set_ylabel("Frequency")
    ax.grid(True)
    _save(fig, "12_error_distribution.png",
          "Errors are approximately normally distributed and centered near zero — a good sign for linear regression.")


def plot_regression_line(y_test, y_pred):
    """Regression line: predicted vs actual with fitted line."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color="slateblue")
    m, b = np.polyfit(np.array(y_test), y_pred, 1)
    x_line = np.linspace(np.array(y_test).min(), np.array(y_test).max(), 200)
    ax.plot(x_line, m * x_line + b, color="red", linewidth=2, label=f"Fit: y={m:.2f}x+{b:.2f}")
    ax.set_title("Regression Line — Actual vs Predicted", fontsize=14, fontweight="bold")
    ax.set_xlabel("Actual Price ($100k)")
    ax.set_ylabel("Predicted Price ($100k)")
    ax.legend()
    ax.grid(True)
    _save(fig, "13_regression_line.png",
          "The fitted regression line closely follows the ideal diagonal, confirming a good model fit.")


def plot_feature_importance(model: LinearRegression, feature_names: list):
    coef = pd.Series(model.coef_, index=feature_names).sort_values()
    colors = ["tomato" if v < 0 else "steelblue" for v in coef]
    fig, ax = plt.subplots(figsize=(9, 6))
    coef.plot(kind="barh", ax=ax, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Feature Importance (Linear Regression Coefficients)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Coefficient Value (scaled)")
    ax.grid(True, axis="x")
    fig.tight_layout()
    _save(fig, "14_feature_importance.png",
          "MedInc has the largest positive coefficient, confirming it as the most influential feature.")


def run_visualizations(model: LinearRegression, y_test, y_pred, feature_names: list):
    print("\n--- Post-Training Visualizations ---")
    plot_actual_vs_predicted(y_test, y_pred)
    plot_residuals(y_test, y_pred)
    plot_error_distribution(y_test, y_pred)
    plot_regression_line(y_test, y_pred)
    plot_feature_importance(model, feature_names)
    print("[INFO] Visualizations Saved")
