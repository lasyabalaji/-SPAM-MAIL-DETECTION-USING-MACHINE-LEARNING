# Spam Mail Detection Using Machine Learning

A college minor project that classifies an email or SMS message as **Spam** or **Not Spam**,
using TF-IDF features and a Multinomial Naive Bayes classifier, with a Streamlit web interface.

## Project structure

```
├── app.py                 # Streamlit web app
├── src/
│   ├── preprocess.py      # text cleaning (lowercase, tokenize, stopwords, stemming)
│   └── train.py           # trains the model and saves it to models/
├── data/
│   └── spam.csv           # SMS Spam Collection dataset (5,572 messages)
├── models/
│   ├── model.pkl          # trained Multinomial Naive Bayes model
│   └── vectorizer.pkl     # fitted TF-IDF vectorizer
├── notebooks/
│   └── sms-spam-detection.ipynb   # exploratory analysis and model comparison
└── requirements.txt
```

## How it works

1. **Preprocessing**: convert to lowercase, tokenize, keep only alphanumeric words, remove stopwords and punctuation, then apply Porter stemming.
2. **Vectorization**: TF-IDF with the top 3,000 words.
3. **Model**: Multinomial Naive Bayes. Several algorithms were compared in the notebook
   (SVC, KNN, Decision Tree, Logistic Regression, Random Forest, AdaBoost, XGBoost and others).
   Naive Bayes gave the best **precision**, which matters most here because flagging a real mail as spam is costly.

## Results

All models were trained on TF-IDF features (3,000 words) with an 80/20 train/test split.

| Model | Accuracy | Precision |
|---|---|---|
| **Multinomial Naive Bayes (used in app)** | **97.1%** | **100%** |
| K-Nearest Neighbors | 90.5% | 100% |
| Random Forest | 97.5% | 98.3% |
| Extra Trees | 97.8% | 97.5% |
| SVC | 97.6% | 97.5% |
| Logistic Regression | 95.6% | 96.0% |
| XGBoost | 96.9% | 94.9% |
| Gradient Boosting | 95.0% | 93.0% |
| Bagging | 95.6% | 86.6% |
| Decision Tree | 93.0% | 83.0% |
| AdaBoost | 92.2% | 82.0% |
| Voting (SVC + NB + Extra Trees) | 98.0% | 98.4% |
| Stacking (SVC + NB + Extra Trees → Random Forest) | 97.7% | 92.5% |

Multinomial Naive Bayes was chosen because it gives **100% precision** (no genuine mail is
marked as spam) together with high accuracy, and it is fast and simple.

Confusion matrix for the final model (test set of 1,034 messages):

| | Predicted Ham | Predicted Spam |
|---|---|---|
| **Actual Ham** | 896 | 0 |
| **Actual Spam** | 30 | 108 |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Train the model (optional, since trained models are already in `models/`):

```bash
python -m src.train
```

Run the web app:

```bash
streamlit run app.py
```

Then open http://localhost:8501, paste a message and click **Predict**.

## Tech stack

Python, scikit-learn, NLTK, pandas, Streamlit
