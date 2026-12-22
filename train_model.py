
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
data = pd.read_csv("dataset/cleaned_news.csv")

# 2. Remove missing values
data = data.dropna(subset=["clean_text", "label"])

# 3. Check labels
data["label"] = data["label"].astype(int)

print("Dataset label counts:")
print(data["label"].value_counts())

# Confirm both classes exist
if set(data["label"].unique()) != {0, 1}:
    raise ValueError("Dataset must contain labels 0 and 1")

# 4. Separate input and output
X = data["clean_text"].astype(str)
y = data["label"]

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)

# 6. Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ))
])

# 7. Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# 8. Evaluate model
predictions = model.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, predictions) * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 9. Save model
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/fake_news_model.pkl")

print("\nModel saved successfully!")
