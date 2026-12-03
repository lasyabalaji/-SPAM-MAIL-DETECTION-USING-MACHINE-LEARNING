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
├── requirements.txt
└── Procfile, setup.sh, nltk.txt   # deployment config
```

## How it works

1. **Preprocessing**: convert to lowercase, tokenize, keep only alphanumeric words, remove stopwords and punctuation, then apply Porter stemming.
2. **Vectorization**: TF-IDF with the top 3,000 words.
3. **Model**: Multinomial Naive Bayes. Several algorithms were compared in the notebook
   (SVC, KNN, Decision Tree, Logistic Regression, Random Forest, AdaBoost, XGBoost and others).
   Naive Bayes gave the best **precision**, which matters most here because flagging a real mail as spam is costly.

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

## Acknowledgements

Dataset: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (UCI Machine Learning Repository).
The modelling approach is based on [KunjMaheshwari/Email-Spam-Detector](https://github.com/KunjMaheshwari/Email-Spam-Detector).
