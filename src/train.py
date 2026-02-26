import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC,SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.ensemble import VotingClassifier



def clean_text(text):
    # Lowercase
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

fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df["title"] = df["title"].apply(clean_text)
df["text"] = df["text"].apply(clean_text)

df["content"] = df["title"] + " " + df["text"]

X_train, X_test, y_train, y_test = train_test_split(
    df["content"],
    df["label"],
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words='english',
    ngram_range=(1,2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

lr = LogisticRegression(max_iter=200)
lr.fit(X_train_vec, y_train)

nb = MultinomialNB()
nb.fit(X_train_vec, y_train)

svm = LinearSVC()
svm.fit(X_train_vec, y_train)

rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train_vec, y_train)

models = [lr, nb, svm, rf]

for model in models:
    preds = model.predict(X_test_vec)
    print(model.__class__.__name__)
    print(classification_report(y_test, preds))

svm_prob = SVC(kernel='linear', probability=True)
svm_prob.fit(X_train_vec, y_train)

voting = VotingClassifier(
    estimators=[
        ('lr', lr),
        ('nb', nb),
        ('svm', svm_prob),
        ('rf', rf)
    ],
    voting='soft'
)

voting.fit(X_train_vec, y_train)

preds = voting.predict(X_test_vec)
print(classification_report(y_test, preds))