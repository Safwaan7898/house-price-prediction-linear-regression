# House Price Prediction using Linear Regression

## Project Overview
An end-to-end machine learning project that predicts California house prices using Linear Regression. The pipeline covers data loading, cleaning, EDA, feature engineering, model training, evaluation, and visualization.

---

## Problem Statement
Predict the **median house value** of California districts based on features such as median income, house age, average rooms, population, and geographic location.

---

## Dataset Description
| Property | Details |
|---|---|
| Source | `sklearn.datasets.fetch_california_housing` |
| Samples | 20,640 |
| Features | 8 numerical |
| Target | `MedHouseVal` — Median house value (×$100k) |
| Missing Values | None |

**Features:** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`

---

## Technologies Used
- Python 3.8+
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- joblib

---

## Project Structure
```
house_price_prediction/
│
├── data/                        # Reserved for external datasets
├── models/
│   └── linear_regression_model.pkl
├── plots/                       # All generated visualizations
├── src/
│   ├── load_data.py             # Dataset loading & display
│   ├── preprocessing.py         # Cleaning, engineering, scaling, split
│   ├── eda.py                   # EDA visualizations
│   ├── train.py                 # Model training
│   ├── evaluate.py              # Evaluation metrics
│   ├── visualization.py         # Post-training plots
│   └── main.py                  # Pipeline entry point
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation
```bash
git clone <repo-url>
cd house_price_prediction
pip install -r requirements.txt
```

---

## How to Run
```bash
python src/main.py
```

---

## Data Preprocessing
1. Remove duplicate rows
2. Drop rows with missing values
3. Engineer new features: `RoomsPerHousehold`, `BedroomRatio`, `PopPerHousehold`
4. Apply `StandardScaler` to all features
5. 80/20 train-test split (random_state=42)

---

## Exploratory Data Analysis
| Plot | File |
|---|---|
| Price Distribution | `01_price_distribution.png` |
| Feature Histograms | `02_histograms.png` |
| Correlation Heatmap | `03_correlation_heatmap.png` |
| Rooms vs Price | `04_rooms_vs_price.png` |
| Income vs Price | `05_income_vs_price.png` |
| House Age vs Price | `06_house_age_vs_price.png` |
| Box Plots | `07_boxplots.png` |
| Pair Plot | `08_pairplot.png` |
| Feature Correlation Bar | `09_feature_correlation_bar.png` |

---

## Machine Learning Model
- **Algorithm:** Linear Regression (`sklearn.linear_model.LinearRegression`)
- **Key hyperparameters:** Default (no regularization)
- **Input features:** 11 (8 original + 3 engineered)

---

## Evaluation Metrics
| Metric | Description |
|---|---|
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| MAE | Mean Absolute Error |
| R² | Coefficient of Determination |

---

## Results
Typical results on the California Housing dataset:

| Metric | Value |
|---|---|
| RMSE | ~0.72 |
| MAE | ~0.53 |
| R² | ~0.60 |

---

## Visualizations (Post-Training)
| Plot | File |
|---|---|
| Actual vs Predicted | `10_actual_vs_predicted.png` |
| Residual Plot | `11_residual_plot.png` |
| Error Distribution | `12_error_distribution.png` |
| Regression Line | `13_regression_line.png` |
| Feature Importance | `14_feature_importance.png` |

---

## Learning Outcomes
- End-to-end ML pipeline development
- Data cleaning and feature engineering
- EDA with professional visualizations
- Linear Regression theory and implementation
- Model evaluation and interpretation
- Modular, production-style Python code

---

## Future Improvements
- Try Ridge / Lasso / ElasticNet regression
- Apply log-transformation to skewed features
- Add cross-validation
- Experiment with ensemble models (Random Forest, XGBoost)
- Deploy as a REST API using FastAPI or Flask

---

## Author
**Machine Learning Internship — Task 02**  
IncodeVision | House Price Prediction Project
