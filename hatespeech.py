from flask import Flask, render_template, request
import pandas as pd
import re
import nltk
import matplotlib
import os

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


app = Flask(__name__)

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Load dataset (FULL PATH)
df = pd.read_csv(
    r"C:\Users\sulth\OneDrive\Desktop\hatespeech\githate\labeled_data.csv"
)

# Select needed columns
df = df[['class', 'tweet']]
df.rename(columns={'class': 'label'}, inplace=True)

# Stopwords + lemmatizer
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Keep only alphabets
    text = re.sub(r'[^a-z\s]', '', text)

    words = text.split()

    # Remove stopwords
    words = [w for w in words if w not in stop_words]

    # Lemmatization
    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)


# Clean dataset
df['clean_tweet'] = df['tweet'].apply(clean_text)

# Features and labels
X = df['clean_tweet']
y = df['label']

# TF-IDF vectorizer
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_tfidf = tfidf.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Better model
model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)

model.fit(X_train, y_train)

# Labels
label_map = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither / Safe"
}


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    user_text = ""

    if request.method == "POST":

        user_text = request.form["sentence"]

        cleaned = clean_text(user_text)

        vector = tfidf.transform([cleaned])

        pred = model.predict(vector)[0]
        probabilities = model.predict_proba(vector)[0]

        prediction = label_map[pred]

        # Pie chart labels
        labels = [
            "Hate Speech",
            "Offensive",
            "Safe"
        ]

        plt.figure(figsize=(5, 5))

        plt.pie(
            probabilities,
            labels=labels,
            autopct="%1.1f%%"
        )

        plt.title("Prediction Probability")

        # FIXED chart path
        chart_path = os.path.join(
            app.root_path,
            "static",
            "chart.png"
        )

        plt.savefig(chart_path)
        plt.close()

    return render_template(
        "index.html",
        prediction=prediction,
        user_text=user_text
    )


if __name__ == "__main__":
    app.run(debug=True)