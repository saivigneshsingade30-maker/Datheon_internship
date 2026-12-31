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
# Sentiment Analysis Using NLP

## Project Overview

This project implements a Natural Language Processing text classification system to identify positive and negative sentiments in movie reviews.

The project uses the NLTK Movie Reviews dataset and applies text preprocessing, TF-IDF vectorization, and machine learning classification algorithms.

## Objectives

- Collect movie review records.
- Clean and preprocess text.
- Remove HTML tags and punctuation.
- Perform stopword removal.
- Apply lemmatization.
- Convert text into numerical TF-IDF features.
- Train Multinomial Naive Bayes.
- Train Logistic Regression.
- Evaluate model performance.
- Predict sentiment from custom user input.

## Technologies Used

- Python
- NLTK
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Dataset

NLTK Movie Reviews Dataset.

The dataset contains:
- Positive movie reviews.
- Negative movie reviews.

## Machine Learning Algorithms

1. Multinomial Naive Bayes
2. Logistic Regression

## Feature Extraction

TF-IDF Vectorization with a maximum of 5000 features.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Project Structure

```text
sentiment-analysis/
├── main.py
├── requirements.txt
├── README.md
├── outputs/
└── models/
```

## How to Run

Install dependencies:

pip install -r requirements.txt

Execute:

python main.py

## Expected Outcome

The system classifies customer or movie reviews into positive and negative sentiment categories and allows users to test custom review phrases.

## Author

S Sai Vignesh

## Project Category

Natural Language Processing | Machine Learning | Text Classification
