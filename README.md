# Amazon Alexa Review Sentiment Analysis

Coursework machine-learning project that classifies Amazon Alexa product reviews as positive or negative.

## Workflow

1. Clean and lemmatize review text.
2. Convert reviews to TF-IDF vectors.
3. Compare Multinomial Naive Bayes, Logistic Regression, and K-Nearest Neighbors.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

Place the dataset at `data/amazon_alexa_data.csv`. It must contain `verified_reviews` and `feedback` columns, then run:

```bash
python alexa_sentiment_analysis.py
```

The dataset is ignored by Git because it was not included in the supplied PDF.
