"""
Fake News Detector - Training Script
Trains an ensemble classifier to distinguish fake from real news articles.
Uses TF-IDF vectorization and a soft voting ensemble of multiple classifiers.
"""

import pandas as pd
import re
import string
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import classification_report


def clean_text(text):
    """
    Preprocess raw news text for model input.
    Normalizes case, removes URLs, handles, hashtags, punctuation, and extra whitespace.
    """
    # Normalize to lowercase for consistent tokenization
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove twitter handles
    text = re.sub(r'@\w+', '', text)
    
    # Remove hashtags
    text = re.sub(r'#\w+', '', text)
    
    # Remove photo credits
    text = re.sub(r'photo by.*', '', text)
    
    # Fix broken apostrophes
    text = text.replace("don t", "don't")
    text = text.replace("won t", "won't")
    text = text.replace("can t", "can't")
    text = text.replace("n t", "n't")
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


# =============================================================================
# Load and prepare dataset
# =============================================================================
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

fake["label"] = 0   # 0 = fake
true["label"] = 1   # 1 = real/true

# Combine datasets and shuffle to avoid label ordering bias
df = pd.concat([fake, true])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Apply text preprocessing to title and body
df["title"] = df["title"].apply(clean_text)
df["text"] = df["text"].apply(clean_text)

# Combine title and text into single feature for classification
df["content"] = df["title"] + " " + df["text"]

# Split data: 80% train, 20% test (stratified to preserve class balance)
X_train, X_test, y_train, y_test = train_test_split(
    df["content"],
    df["label"],
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

# =============================================================================
# TF-IDF vectorization
# =============================================================================
# Convert text to numerical features using term frequency-inverse document frequency
vectorizer = TfidfVectorizer(
    max_features=5000,       # Limit vocabulary size to top 5000 terms (reduces overfitting)
    stop_words='english',    # Remove common words that add little signal
    ngram_range=(1, 1)       # Unigrams only (bigrams removed for simplicity)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =============================================================================
# Define base classifiers for the ensemble
# =============================================================================
lr = LogisticRegression(max_iter=200, n_jobs=-1)
nb = MultinomialNB()

# Calibrate SVM to get probability estimates (required for soft voting)
svm = LinearSVC()
svm_calibrated = CalibratedClassifierCV(svm)

sgd = SGDClassifier(loss='log_loss')

# Soft voting ensemble: combines predictions via averaged class probabilities
voting = VotingClassifier(
    estimators=[
        ('lr', lr),
        ('nb', nb),
        ('sgd', sgd),
        ('svm', svm_calibrated)
    ],
    voting='soft',
    n_jobs=-1
)

# Train the ensemble on vectorized training data
voting.fit(X_train_vec, y_train)

# Evaluate on test set and print precision, recall, F1-score
preds = voting.predict(X_test_vec)
print(classification_report(y_test, preds))

# Persist trained model and vectorizer for inference
joblib.dump(voting, "models/ensemble.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")