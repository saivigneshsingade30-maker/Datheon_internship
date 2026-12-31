# ============================================================
# CALIFORNIA HOUSING PRICE PREDICTION USING MACHINE LEARNING
# Internship Project
# ============================================================

# 1. IMPORT REQUIRED LIBRARIES

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler, PolynomialFeatures

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge, Lasso

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")


# 2. CREATE OUTPUT DIRECTORY

os.makedirs("outputs", exist_ok=True)


# 3. LOAD CALIFORNIA HOUSING DATASET

print("\nLoading California Housing Dataset...")

housing = fetch_california_housing(as_frame=True)

df = housing.frame

print("\nDataset Loaded Successfully!")

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())


# 4. SEPARATE FEATURES AND TARGET

X = df.drop("MedHouseVal", axis=1)

y = df["MedHouseVal"]

print("\nInput Features:")
print(X.columns.tolist())

print("\nTarget Variable: MedHouseVal")


# 5. CHECK MISSING VALUES

print("\nMissing Values Before Imputation:")
print(X.isnull().sum())

imputer = SimpleImputer(strategy="median")

X_imputed = pd.DataFrame(
    imputer.fit_transform(X),
    columns=X.columns
)

print("\nMissing Values After Imputation:")
print(X_imputed.isnull().sum())


# 6. EXPLORATORY DATA ANALYSIS

print("\nGenerating Correlation Heatmap...")

plt.figure(figsize=(12, 8))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("California Housing Correlation Heatmap")

plt.tight_layout()

plt.savefig("outputs/correlation_heatmap.png")

plt.show()


# 7. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)

print("Testing Data Shape:", X_test.shape)


# 8. MULTICOLLINEARITY ANALYSIS USING VIF

print("\nCalculating Variance Inflation Factor...")

vif_imputer = SimpleImputer(strategy="median")

X_vif = vif_imputer.fit_transform(X_train)

X_vif = pd.DataFrame(
    X_vif,
    columns=X.columns
)

vif_data = pd.DataFrame()

vif_data["Feature"] = X_vif.columns

vif_data["VIF"] = [
    variance_inflation_factor(X_vif.values, i)
    for i in range(X_vif.shape[1])
]

print("\nVariance Inflation Factor:")
print(vif_data)

vif_data.to_csv("outputs/vif_results.csv", index=False)


# 9. FEATURE ENGINEERING AND MODEL PIPELINE

def create_pipeline(model):

    pipeline = Pipeline([

        # Handle missing values
        ("imputer", SimpleImputer(strategy="median")),

        # Generate interaction features
        ("features", PolynomialFeatures(
            degree=2,
            interaction_only=True,
            include_bias=False
        )),

        # Standardize features
        ("scaler", StandardScaler()),

        # Regression model
        ("model", model)

    ])

    return pipeline


# 10. ORDINARY LEAST SQUARES REGRESSION

print("\nTraining OLS Regression Model...")

ols_model = create_pipeline(
    LinearRegression()
)

ols_model.fit(X_train, y_train)

print("OLS Model Training Completed!")


# 11. RIDGE REGRESSION WITH GRIDSEARCHCV

print("\nTraining Ridge Regression Model...")

ridge_pipeline = create_pipeline(
    Ridge()
)

ridge_parameters = {
    "model__alpha": [0.01, 0.1, 1, 10, 100]
}

ridge_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=ridge_parameters,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)

ridge_model = ridge_search.best_estimator_

print("Best Ridge Parameters:")
print(ridge_search.best_params_)

print("Ridge Training Completed!")


# 12. LASSO REGRESSION WITH GRIDSEARCHCV

print("\nTraining Lasso Regression Model...")

lasso_pipeline = create_pipeline(
    Lasso(max_iter=20000)
)

lasso_parameters = {
    "model__alpha": [0.0001, 0.001, 0.01, 0.1, 1]
}

lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid=lasso_parameters,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)

lasso_model = lasso_search.best_estimator_

print("Best Lasso Parameters:")
print(lasso_search.best_params_)

print("Lasso Training Completed!")


# 13. MODEL PREDICTIONS

print("\nGenerating Predictions...")

models = {
    "OLS": ols_model,
    "Ridge": ridge_model,
    "Lasso": lasso_model
}

predictions = {}

for name, model in models.items():

    predictions[name] = model.predict(X_test)


# 14. MODEL EVALUATION

print("\nEvaluating Models...")

results = []

for name, y_pred in predictions.items():

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    mae = mean_absolute_error(
        y_test, y_pred
    )

    r2 = r2_score(
        y_test, y_pred
    )

    results.append({

        "Model": name,

        "RMSE": rmse,

        "MAE": mae,

        "R2 Score": r2

    })


# 15. DISPLAY MODEL COMPARISON

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# 16. IDENTIFY BEST MODEL

best_model = results_df.loc[
    results_df["RMSE"].idxmin()
]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model["Model"])

print("RMSE:", best_model["RMSE"])

print("MAE:", best_model["MAE"])

print("R2 Score:", best_model["R2 Score"])


# 17. ACTUAL VS PREDICTED GRAPH

print("\nGenerating Actual vs Predicted Graph...")

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

for ax, (name, y_pred) in zip(
    axes, predictions.items()
):

    ax.scatter(
        y_test,
        y_pred,
        alpha=0.3
    )

    min_value = min(y_test.min(), y_pred.min())

    max_value = max(y_test.max(), y_pred.max())

    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    ax.set_title(name + " Regression")

    ax.set_xlabel("Actual House Values")

    ax.set_ylabel("Predicted House Values")

plt.suptitle("Actual vs Predicted House Values")

plt.tight_layout()

plt.savefig(
    "outputs/actual_vs_predicted.png"
)

plt.show()


# 18. RESIDUAL DISTRIBUTION GRAPH

print("\nGenerating Residual Distribution Graph...")

plt.figure(figsize=(10, 6))

for name, y_pred in predictions.items():

    residuals = y_test - y_pred

    sns.kdeplot(
        residuals,
        label=name
    )

plt.axvline(
    x=0,
    linestyle="--"
)

plt.xlabel("Residual Values")

plt.ylabel("Density")

plt.title("Residual Distribution Comparison")

plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/residual_distribution.png"
)

plt.show()


# 19. SAVE PREDICTIONS

prediction_df = pd.DataFrame({

    "Actual": y_test.values,

    "OLS_Predicted": predictions["OLS"],

    "Ridge_Predicted": predictions["Ridge"],

    "Lasso_Predicted": predictions["Lasso"]

})

prediction_df.to_csv(
    "outputs/predictions.csv",
    index=False
)


# 20. FINAL PROJECT STATUS

print("\n======================================")

print("CALIFORNIA HOUSING PRICE PREDICTION")

print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")

print("======================================")

print("\nGenerated Files:")

print("1. correlation_heatmap.png")

print("2. actual_vs_predicted.png")

print("3. residual_distribution.png")

print("4. vif_results.csv")

print("5. model_comparison.csv")

print("6. predictions.csv")

print("\nAll outputs are saved in the outputs folder.")