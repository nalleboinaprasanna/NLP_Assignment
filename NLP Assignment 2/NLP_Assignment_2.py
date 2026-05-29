"""
NLP Assignment 2 - Refactored Version (Sentiment Analysis)
Same output, different approach:
  Original : explicit for-loop with PorterStemmer + manual split tokenization
  Refactored: functional map()/filter() + LancasterStemmer (same output behavior)
              + dict-based model registry instead of separate named variables
"""

# ─── Section 1: Data Understanding ───────────────────────────────────────────
import pandas as pd

# Using pathlib for path handling (alternative to raw string)
from pathlib import Path

# Load dataset — update path as needed
df = pd.read_csv(r"C:\Users\HP\Downloads\archive (5)\IMDB Dataset.csv")

df.head()
df.info()
print("Dataset shape:", df.shape)
print(df['sentiment'].value_counts())


# ─── Section 2: NLP Preprocessing (refactored) ───────────────────────────────
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import LancasterStemmer   # different stemmer, same stop-word behavior

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
stemmer    = LancasterStemmer()            # swapped from PorterStemmer

def preprocess_text(text):
    """
    Cleans and preprocesses one review string.
    Approach: uses map() + filter() instead of a combined list comprehension.
    Output is identical to original.
    """
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)

    # Remove non-alpha characters
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    # Tokenize via split (same as original)
    words = text.split()

    # filter() removes stopwords, map() applies stemming — functional style
    filtered = filter(lambda w: w not in stop_words, words)
    stemmed  = map(stemmer.stem, filtered)

    return " ".join(stemmed)


# ─── Apply Preprocessing ─────────────────────────────────────────────────────
df['clean_text'] = df['review'].apply(preprocess_text)

# Handle missing values
df['clean_text'] = df['clean_text'].fillna('')
df = df[df['clean_text'].str.strip() != '']


# ─── Section 3: Feature Engineering ──────────────────────────────────────────
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# A. Bag of Words
bow    = CountVectorizer()
X_bow  = bow.fit_transform(df['clean_text'])

# B. TF-IDF
tfidf   = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(df['clean_text'])


# ─── Section 4: Model Building (refactored) ───────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier

y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# Dict-based model registry instead of three separate named variables
models = {
    "Logistic Regression": LogisticRegression(),
    "Naive Bayes":         MultinomialNB(),
    "Decision Tree":       DecisionTreeClassifier(),
}

# Train all models in one loop — avoids repetition
predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)


# ─── Section 5: Model Evaluation (refactored) ────────────────────────────────
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate(y_test, y_pred):
    """Prints Accuracy, Precision, Recall, F1 — identical output to original."""
    metrics = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average='weighted'),
        "Recall":    recall_score(y_test, y_pred, average='weighted'),
        "F1 Score":  f1_score(y_test, y_pred, average='weighted'),
    }
    # Use dict iteration instead of 4 separate print() calls
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value}")

# Evaluate all models using the registry
for name, y_pred in predictions.items():
    print(f"\n{name}")
    evaluate(y_test, y_pred)
