
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download English stop words
nltk.download("stopwords")

# Load dataset
data = pd.read_csv("dataset/news.csv")

# Initialize stop words
stop_words = set(stopwords.words("english"))

# Initialize stemmer
stemmer = PorterStemmer()


# Function to clean news text
def clean_text(text):

    # Convert text to lowercase
    text = str(text).lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z\s]", "", text)

    # Split text into words (tokenization)
    words = text.split()

    # Remove stop words
    words = [word for word in words if word not in stop_words]

    # Apply stemming
    words = [stemmer.stem(word) for word in words]

    # Join words into a sentence
    return " ".join(words)


# Apply preprocessing
data["clean_text"] = data["text"].apply(clean_text)

# Display original and cleaned text
print(data[["text", "clean_text"]])

# Save processed dataset
data.to_csv("dataset/cleaned_news.csv", index=False)

print("\nText preprocessing completed!")
