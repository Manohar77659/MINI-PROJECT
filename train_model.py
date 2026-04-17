import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction import text

# LOAD DATA
df = pd.read_csv("FMC_DATASET.csv")
df = df[["report", "severity"]].dropna()
df = df.drop_duplicates(subset="report")
df = df.sample(frac=1, random_state=42)

# CLEAN TEXT
def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|www\S+", "", t)
    t = re.sub(r"[^a-zA-Z\s]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

df["report"] = df["report"].apply(clean_text)

X = df["report"]
y = df["severity"]

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# STOP WORDS
custom_stops = text.ENGLISH_STOP_WORDS.union({
    "campus", "college", "university", "department", "student"
})

# MODEL
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words=list(custom_stops),
        ngram_range=(1,2),
        max_features=12000
    )),
    ("clf", LogisticRegression(
        class_weight="balanced",
        max_iter=5000
    ))
])

# TRAIN
model.fit(X_train, y_train)

# EVAL
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# SAVE
os.makedirs("saved_model", exist_ok=True)
joblib.dump(model, "saved_model/severity_model.pkl")

print("Model saved!")