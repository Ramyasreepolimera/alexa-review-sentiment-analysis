"""Train sentiment classifiers on Amazon Alexa product reviews."""
from pathlib import Path
import re

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier


DATA_PATH = Path("data/amazon_alexa_data.csv")
TEXT_COLUMN = "verified_reviews"
TARGET_COLUMN = "feedback"


def clean_review(review, lemmatizer, stop_words):
    text = re.sub(r"[^A-Za-z]", " ", str(review).lower())
    tokens = word_tokenize(text)
    return " ".join(
        lemmatizer.lemmatize(token) for token in tokens if token not in stop_words
    )


def evaluate(name, model, x_train, x_test, y_train, y_test):
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"\n{name}")
    print(f"Train accuracy: {model.score(x_train, y_train):.3f}")
    print(f"Test accuracy:  {model.score(x_test, y_test):.3f}")
    print(classification_report(y_test, predictions))
    sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} confusion matrix")
    plt.xlabel("Predicted sentiment")
    plt.ylabel("Actual sentiment")
    plt.show()


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)

    dataset = pd.read_csv(DATA_PATH).dropna(subset=[TEXT_COLUMN, TARGET_COLUMN])
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))
    cleaned_reviews = [
        clean_review(review, lemmatizer, stop_words)
        for review in dataset[TEXT_COLUMN]
    ]

    vectorizer = TfidfVectorizer(max_features=1500)
    features = vectorizer.fit_transform(cleaned_reviews)
    target = dataset[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.30, random_state=42, stratify=target
    )

    for name, model in {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=4),
    }.items():
        evaluate(name, model, x_train, x_test, y_train, y_test)


if __name__ == "__main__":
    main()
