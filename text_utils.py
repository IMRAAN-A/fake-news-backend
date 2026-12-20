
import re
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load English stop words
stop_words = set(stopwords.words("english")) - {
    "no", "nor", "not"
}

# Initialize stemmer
stemmer = PorterStemmer()


def clean_text(text):

    # Convert to lowercase
    text = str(text).lower()

    # Remove punctuation and numbers
    text = re.sub(r"[^a-z\s]", "", text)

    # Split sentence into words
    words = text.split()

    # Remove stop words
    words = [
        word for word in words
        if word not in stop_words
    ]

    # Apply stemming
    words = [
        stemmer.stem(word)
        for word in words
    ]

    # Return cleaned text
    return " ".join(words)
