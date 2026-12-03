"""Text cleaning shared by training (src/train.py) and the web app (app.py).

Both must use exactly the same steps, otherwise the model sees different
words at prediction time than it saw during training.
"""
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download the NLTK data we need (only downloads the first time).
# 'punkt_tab' is required by newer NLTK versions, 'punkt' by older ones.
for _pkg in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(_pkg, quiet=True)

_ps = PorterStemmer()
_STOP_WORDS = set(stopwords.words("english"))  # load once, not per word


def transform_text(text: str) -> str:
    """Lowercase, tokenize, drop non-alphanumeric tokens, stopwords and
    punctuation, then stem each word."""
    tokens = nltk.word_tokenize(text.lower())
    words = [
        _ps.stem(t)
        for t in tokens
        if t.isalnum() and t not in _STOP_WORDS and t not in string.punctuation
    ]
    return " ".join(words)
