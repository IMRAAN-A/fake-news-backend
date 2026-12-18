
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# 1. Load cleaned dataset
data = pd.read_csv("dataset/cleaned_news.csv")
data = data.dropna(subset=["clean_text", "label"])

# 2. Separate features and labels
X = data["clean_text"]
y = data["label"].astype(int)

# 3. Create the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)

# 4. Load the saved ML model
model = joblib.load("model/fake_news_model.pkl")

# 5. Predict test data
predictions = model.predict(X_test)

# 6. Calculate evaluation metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, pos_label=0, zero_division=0
)
recall = recall_score(
    y_test, predictions, pos_label=0, zero_division=0
)
f1 = f1_score(
    y_test, predictions, pos_label=0, zero_division=0
)

# 7. Display results
print("\nFAKE NEWS MODEL EVALUATION")
print("--------------------------")

print("Accuracy:", accuracy * 100, "%")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# 8. Display detailed report
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["FAKE", "REAL"],
    zero_division=0
))

# 9. Create confusion matrix
cm = confusion_matrix(y_test, predictions, labels=[0, 1])

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["FAKE", "REAL"]
)

display.plot(cmap="Blues")
plt.title("Fake News Detection - Confusion Matrix")
plt.tight_layout()

# 10. Save graph
plt.savefig("model/confusion_matrix.png")

plt.show()

print("\nEvaluation completed!")
