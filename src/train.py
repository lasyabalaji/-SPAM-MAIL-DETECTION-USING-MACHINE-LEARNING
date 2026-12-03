"""Train the spam classifier and save it to models/.

Run from the project root:
    python -m src.train
"""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.preprocess import transform_text

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "spam.csv"
MODEL_DIR = ROOT / "models"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, encoding="latin-1")
    df = df[["v1", "v2"]].rename(columns={"v1": "target", "v2": "text"})
    df["target"] = (df["target"] == "spam").astype(int)  # spam = 1, ham = 0
    return df.drop_duplicates(keep="first")


def main() -> None:
    df = load_data()
    print(f"Loaded {len(df)} messages ({df['target'].sum()} spam)")

    df["transformed_text"] = df["text"].apply(transform_text)

    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df["transformed_text"])
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    MODEL_DIR.mkdir(exist_ok=True)
    with open(MODEL_DIR / "vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf, f)
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"Saved model and vectorizer to {MODEL_DIR}")


if __name__ == "__main__":
    main()
