import re
import string
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, classification_report
from src.constants import *

data = pd.read_csv(CSV_PATH)

def preprocess_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r"http\\S+|www\\S+|https\\S+", "", text)
    text = re.sub(r"@\\w+|#\\w+", "", text)
    text = re.sub(r"\\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\\s+", " ", text).strip()

    return text

data["clean_text"] = data["full_text"].apply(preprocess_text)
X_train, X_test, y_train, y_test = train_test_split(
    data["clean_text"],
    data["label"],
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=data["label"]
)
tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    max_features=50000
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = LogisticRegression(
    solver="saga",
    penalty="l2",
    class_weight="balanced",
    max_iter=2000,
    random_state=218,
    n_jobs=-1
)

model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)

print("Results - TFIDF + Logistic Regression")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nMacro F1 Score:")
print(f1_score(y_test, y_pred, average="macro"))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))