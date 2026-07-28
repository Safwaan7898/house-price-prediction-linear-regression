"""
eda.py
Generates and saves all EDA visualizations for the California Housing dataset.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
FIGSIZE = (10, 6)
DPI = 150


def _save(fig: plt.Figure, filename: str, observation: str):
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")
    print(f"  Observation:\n  {observation}\n")


def plot_price_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.histplot(df["MedHouseVal"], bins=50, kde=True, color="steelblue", ax=ax)
    ax.set_title("House Price Distribution", fontsize=15, fontweight="bold")
    ax.set_xlabel("Median House Value ($100k)")
    ax.set_ylabel("Frequency")
    ax.grid(True)
    _save(fig, "01_price_distribution.png",
          "House prices are right-skewed with most values concentrated below $3 (×$100k).")


def plot_histogram_all(df: pd.DataFrame):
    num_cols = df.select_dtypes("number").columns.tolist()
    n = len(num_cols)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 4))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.histplot(df[col], bins=40, kde=True, ax=axes[i], color="teal")
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel("")
        axes[i].grid(True)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature Histograms", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "02_histograms.png",
          "Most numerical features show skewed distributions, suggesting potential benefit from log-transformation.")


def plot_correlation_heatmap(df: pd.DataFrame):
    import numpy as np
    fig, ax = plt.subplots(figsize=(12, 9))
    corr = df.select_dtypes("number").corr()
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save(fig, "03_correlation_heatmap.png",
          "MedInc (median income) has the strongest positive correlation with house prices.")


def plot_area_vs_price(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sc = ax.scatter(df["AveRooms"], df["MedHouseVal"],
                    alpha=0.3, c=df["MedHouseVal"], cmap="viridis", s=10)
    plt.colorbar(sc, ax=ax, label="Median House Value")
    ax.set_title("Average Rooms vs House Price", fontsize=15, fontweight="bold")
    ax.set_xlabel("Average Rooms per Household")
    ax.set_ylabel("Median House Value ($100k)")
    ax.set_xlim(0, 20)
    ax.grid(True)
    _save(fig, "04_rooms_vs_price.png",
          "Houses with more rooms tend to have higher prices, though the relationship is non-linear.")


def plot_income_vs_price(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sc = ax.scatter(df["MedInc"], df["MedHouseVal"],
                    alpha=0.3, c=df["MedHouseVal"], cmap="plasma", s=10)
    plt.colorbar(sc, ax=ax, label="Median House Value")
    ax.set_title("Median Income vs House Price", fontsize=15, fontweight="bold")
    ax.set_xlabel("Median Income (×$10k)")
    ax.set_ylabel("Median House Value ($100k)")
    ax.grid(True)
    _save(fig, "05_income_vs_price.png",
          "Median income is the strongest predictor — higher income areas have significantly higher house prices.")


def plot_house_age_vs_price(df: pd.DataFrame):
    tmp = df[["HouseAge", "MedHouseVal"]].copy()
    tmp["AgeBin"] = pd.cut(tmp["HouseAge"], bins=5).astype(str)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.boxplot(data=tmp, x="AgeBin", y="MedHouseVal", hue="AgeBin",
                palette="Set2", ax=ax, legend=False)
    ax.set_title("House Age vs Price", fontsize=15, fontweight="bold")
    ax.set_xlabel("House Age (binned)")
    ax.set_ylabel("Median House Value ($100k)")
    ax.grid(True)
    fig.tight_layout()
    _save(fig, "06_house_age_vs_price.png",
          "Older houses do not necessarily have lower prices; location and income dominate over age.")


def plot_boxplots(df: pd.DataFrame):
    num_cols = [c for c in df.select_dtypes("number").columns if c != "MedHouseVal"]
    n = len(num_cols)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 4))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.boxplot(y=df[col], ax=axes[i], color="lightcoral")
        axes[i].set_title(col, fontsize=11)
        axes[i].grid(True)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature Box Plots (Outlier Detection)", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "07_boxplots.png",
          "Several features (AveRooms, AveBedrms, Population) contain significant outliers.")


def plot_pairplot(df: pd.DataFrame):
    cols = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "MedHouseVal"]
    fig = sns.pairplot(df[cols], diag_kind="kde", plot_kws={"alpha": 0.3, "s": 10},
                       corner=True).fig
    fig.suptitle("Pair Plot — Key Features", fontsize=15, fontweight="bold", y=1.01)
    _save(fig, "08_pairplot.png",
          "MedInc shows the clearest linear relationship with MedHouseVal among all features.")


def plot_feature_correlation_bar(df: pd.DataFrame):
    corr = df.select_dtypes("number").corr()["MedHouseVal"].drop("MedHouseVal").sort_values()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    colors = ["tomato" if v < 0 else "steelblue" for v in corr]
    corr.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("Feature Correlation with House Price", fontsize=15, fontweight="bold")
    ax.set_xlabel("Pearson Correlation Coefficient")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(True, axis="x")
    fig.tight_layout()
    _save(fig, "09_feature_correlation_bar.png",
          "MedInc has the highest positive correlation; Latitude shows a notable negative correlation.")


def run_eda(df: pd.DataFrame):
    print("\n--- Exploratory Data Analysis ---")
    plot_price_distribution(df)
    plot_histogram_all(df)
    plot_correlation_heatmap(df)
    plot_area_vs_price(df)
    plot_income_vs_price(df)
    plot_house_age_vs_price(df)
    plot_boxplots(df)
    plot_pairplot(df)
    plot_feature_correlation_bar(df)
    print("[INFO] EDA Completed")
