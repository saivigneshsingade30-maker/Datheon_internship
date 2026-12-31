# Datheon_internship
# California Housing Price Prediction Using Machine Learning

## Project Overview

This project predicts median house values in California using Machine Learning regression algorithms.

The project uses the California Housing dataset and compares three regression models: Ordinary Least Squares (OLS), Ridge Regression (L2), and Lasso Regression (L1).

## Objectives

- Predict median California house values.
- Perform data preprocessing and missing value imputation.
- Engineer interaction features.
- Analyze multicollinearity.
- Standardize numerical features.
- Train and compare three regression algorithms.
- Optimize hyperparameters using GridSearchCV.
- Evaluate models using RMSE, MAE, and R².

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Statsmodels

## Machine Learning Algorithms

1. Ordinary Least Squares (OLS)
2. Ridge Regression (L2 Regularization)
3. Lasso Regression (L1 Regularization)

## Dataset

California Housing Dataset from Scikit-learn.

Input features include:
- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Average Occupancy
- Latitude
- Longitude

Target:
- Median House Value

## Project Structure

```text
California-Housing-Price-Prediction/
│
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
└── outputs/
    ├── correlation_heatmap.png
    ├── actual_vs_predicted.png
    └── residual_distribution.png
```

## Model Evaluation

The models are evaluated using:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score

## How to Run

1. Clone this repository.
2. Install the required libraries:

   pip install -r requirements.txt

3. Execute:

   python main.py

## Expected Outcome

Compare OLS, Ridge, and Lasso regression models and identify the best-performing model based on evaluation metrics.

## Author

S Sai Vignesh

## Project Category

Machine Learning | Regression | House Price Prediction
