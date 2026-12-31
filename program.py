# ============================================================
# SENTIMENT ANALYSIS USING NATURAL LANGUAGE PROCESSING
# Datheon Internship Project
# ============================================================

# 1. IMPORT LIBRARIES

import os
import re
import warnings
import nltk
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import movie_reviews, stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# 2. CREATE OUTPUT DIRECTORY

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)


# 3. DOWNLOAD NLTK DATASETS

print("\nDownloading NLTK datasets...")

nltk.download("movie_reviews")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

print("NLTK datasets downloaded successfully!")


# 4. LOAD SENTIMENT DATASET

print("\nLoading Movie Reviews Dataset...")

reviews = []

labels = []

for category in movie_reviews.categories():

    for fileid in movie_reviews.fileids(category):

        review = movie_reviews.raw(fileid)

        reviews.append(review)

        labels.append(category)

df = pd.DataFrame({
    "review": reviews,
    "sentiment": labels
})

print("\nDataset Loaded Successfully!")

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nSentiment Distribution:")

print(df["sentiment"].value_counts())


# 5. TEXT PREPROCESSING

stop_words = set(stopwords.words("english"))

lemmatizer = WordNetLemmatizer()


def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenization
    words = text.split()

    # Stopword removal and lemmatization
    cleaned_words = []

    for word in words:

        if word not in stop_words and len(word) > 2:

            cleaned_words.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(cleaned_words)


print("\nCleaning Review Text...")

df["cleaned_review"] = df["review"].apply(clean_text)

print("\nText Preprocessing Completed!")

print(df[["review", "cleaned_review"]].head())


# 6. CONVERT SENTIMENT LABELS

df["sentiment_label"] = df["sentiment"].map({
    "pos": 1,
    "neg": 0
})

X = df["cleaned_review"]

y = df["sentiment_label"]


# 7. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))

print("Testing Samples:", len(X_test))


# 8. TF-IDF VECTORIZATION

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Vectorization Completed!")

print("Training Matrix Shape:", X_train_tfidf.shape)

print("Testing Matrix Shape:", X_test_tfidf.shape)


# 9. TRAIN MULTINOMIAL NAIVE BAYES

print("\nTraining Multinomial Naive Bayes...")

nb_model = MultinomialNB()

nb_model.fit(X_train_tfidf, y_train)

nb_predictions = nb_model.predict(X_test_tfidf)

print("Naive Bayes Training Completed!")


# 10. TRAIN LOGISTIC REGRESSION

print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train_tfidf, y_train)

lr_predictions = lr_model.predict(X_test_tfidf)

print("Logistic Regression Training Completed!")


# 11. MODEL EVALUATION

def evaluate_model(name, actual, predicted):

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(actual, predicted)

    recall = recall_score(actual, predicted)

    f1 = f1_score(actual, predicted)

    print(f"\n{name} Classification Report:")

    print(
        classification_report(
            actual,
            predicted,
            target_names=["Negative", "Positive"]
        )
    )

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


# Evaluate Naive Bayes

nb_results = evaluate_model(
    "Multinomial Naive Bayes",
    y_test,
    nb_predictions
)


# Evaluate Logistic Regression

lr_results = evaluate_model(
    "Logistic Regression",
    y_test,
    lr_predictions
)


# 12. MODEL COMPARISON

results_df = pd.DataFrame([
    nb_results,
    lr_results
])

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# 13. CONFUSION MATRIX VISUALIZATION

def plot_confusion_matrix(actual, predicted, model_name, filename):

    cm = confusion_matrix(actual, predicted)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.title(model_name + " Confusion Matrix")

    plt.xlabel("Predicted Sentiment")

    plt.ylabel("Actual Sentiment")

    plt.tight_layout()

    plt.savefig(filename)

    plt.close()


plot_confusion_matrix(
    y_test,
    nb_predictions,
    "Naive Bayes",
    "outputs/confusion_matrix_nb.png"
)

plot_confusion_matrix(
    y_test,
    lr_predictions,
    "Logistic Regression",
    "outputs/confusion_matrix_lr.png"
)


# 14. MODEL COMPARISON GRAPH

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Sentiment Analysis Model Comparison")

plt.ylabel("Score")

plt.ylim(0, 1)

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig("outputs/model_comparison.png")

plt.close()


# 15. SAVE TRAINED MODELS

joblib.dump(
    nb_model,
    "models/naive_bayes_model.pkl"
)

joblib.dump(
    lr_model,
    "models/logistic_regression_model.pkl"
)

joblib.dump(
    tfidf,
    "models/tfidf_vectorizer.pkl"
)

print("\nModels Saved Successfully!")


# 16. LIVE SENTIMENT PREDICTION FUNCTION

def predict_sentiment(text):

    cleaned_text = clean_text(text)

    if not cleaned_text.strip():

        return "Unable to predict: Please enter meaningful text."

    text_vector = tfidf.transform([cleaned_text])

    nb_prediction = nb_model.predict(text_vector)[0]

    lr_prediction = lr_model.predict(text_vector)[0]

    nb_sentiment = (
        "Positive" if nb_prediction == 1 else "Negative"
    )

    lr_sentiment = (
        "Positive" if lr_prediction == 1 else "Negative"
    )

    print("\nOriginal Review:", text)

    print("Naive Bayes Prediction:", nb_sentiment)

    print("Logistic Regression Prediction:", lr_sentiment)

    return nb_sentiment, lr_sentiment


# 17. TEST CUSTOM USER INPUT

print("\n========== LIVE SENTIMENT PREDICTION ==========")

while True:

    user_input = input(
        "\nEnter a review (or type 'exit' to stop): "
    )

    if user_input.lower().strip() == "exit":

        print("Sentiment Analysis Completed!")

        break

    predict_sentiment(user_input)


# 18. FINAL STATUS

print("\n======================================")

print("SENTIMENT ANALYSIS PROJECT COMPLETED!")

print("======================================")

print("\nGenerated Files:")

print("1. confusion_matrix_nb.png")

print("2. confusion_matrix_lr.png")

print("3. model_comparison.png")

print("4. model_comparison.csv")

print("\nAll outputs are available in the outputs folder.")