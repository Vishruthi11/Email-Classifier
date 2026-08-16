"""
Trains a TF-IDF + Multinomial Naive Bayes spam classifier on dataset.csv
and saves the fitted vectorizer + model to model.joblib.

Run once: python train_model.py
"""
import csv
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "dataset.csv"
MODEL_PATH = "model.joblib"


def load_dataset(path):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(1 if row["label"].strip().lower() == "spam" else 0)
    return texts, labels


def main():
    texts, labels = load_dataset(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds, target_names=["ham", "spam"]))

    # Refit on full dataset for the deployed model
    X_full_vec = vectorizer.fit_transform(texts)
    model.fit(X_full_vec, labels)

    joblib.dump({"vectorizer": vectorizer, "model": model}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
