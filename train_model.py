
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the cleaned dataset
data = pd.read_csv("dataset/cleaned_news.csv")

# 2. Remove rows with missing text or labels
data = data.dropna(subset=["clean_text", "label"])

# 3. Separate input text and output labels
X = data["clean_text"]
y = data["label"].astype(int)

# 4. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)

# 5. Create the machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 6. Train the model
model.fit(X_train, y_train)

print("Model training completed!")

# 7. Predict test data
predictions = model.predict(X_test)

# 8. Evaluate the model
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# 9. Save the trained model
joblib.dump(model, "model/fake_news_model.pkl")

print("\nModel saved successfully!")
