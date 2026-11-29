"""
Task 1: Email Spam Classification
Arch Technologies - Machine Learning Internship (Month 1)

Dataset: Kaggle "SMS Spam Collection" (spam.csv)  OR any Kaggle email spam CSV
         with a label column and a text column.
Usage:   python email_spam_classifier.py --data spam.csv
"""

import argparse
import re
import string

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


# ---------------------------------------------------------------- 1. LOAD
def load_data(path):
    df = pd.read_csv(path, encoding="latin-1")
    # Common Kaggle layouts: (v1, v2) or (label/Category, text/Message/email)
    cols = {c.lower(): c for c in df.columns}
    label_col = next(cols[c] for c in ("v1", "label", "category", "class", "spam") if c in cols)
    text_col = next(cols[c] for c in ("v2", "text", "message", "email", "body") if c in cols)
    df = df[[label_col, text_col]].copy()
    df.columns = ["label", "text"]
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    # Normalise labels to 1 = spam, 0 = ham
    df["label"] = df["label"].astype(str).str.lower().map(
        lambda x: 1 if x in ("spam", "1", "true") else 0)
    return df


# ---------------------------------------------------------- 2. PREPROCESS
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)      # links
    text = re.sub(r"\S+@\S+", " emailaddr ", text)          # email addresses
    text = re.sub(r"\d+", " num ", text)                    # numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


# ------------------------------------------------------------------ 3. EDA
def plot_class_distribution(df):
    plt.figure(figsize=(5, 4))
    sns.countplot(x=df["label"].map({0: "Not Spam", 1: "Spam"}), palette="Set2")
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig("01_class_distribution.png", dpi=150)
    plt.close()


def plot_confusion(cm, name, fname):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Spam", "Spam"], yticklabels=["Not Spam", "Spam"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


# -------------------------------------------------------------------- MAIN
def main(path):
    df = load_data(path)
    print("Dataset shape:", df.shape)
    print(df["label"].value_counts().rename({0: "ham", 1: "spam"}), "\n")
    plot_class_distribution(df)

    df["clean"] = df["text"].apply(clean_text)

    # 4. Train / test split (stratified keeps spam ratio equal)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

    # 5. Feature extraction: TF-IDF with unigrams + bigrams
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=2)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # 6. Models
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced"),
    }

    results, fitted = [], {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        pred = model.predict(X_test_vec)
        fitted[name] = model
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-score": f1_score(y_test, pred),
        })
        print(f"===== {name} =====")
        print(classification_report(y_test, pred, target_names=["Not Spam", "Spam"]))
        plot_confusion(confusion_matrix(y_test, pred), name,
                       f"02_cm_{name.replace(' ', '_').lower()}.png")

    res_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
    print("\nModel comparison:\n", res_df.round(4).to_string(index=False))
    res_df.to_csv("model_comparison.csv", index=False)

    # 7. Save best model + vectorizer
    best_name = res_df.iloc[0]["Model"]
    joblib.dump(fitted[best_name], "spam_model.pkl")
    joblib.dump(tfidf, "tfidf_vectorizer.pkl")
    print(f"\nBest model: {best_name} (saved to spam_model.pkl)")

    # 8. Demo predictions
    samples = [
        "Congratulations! You have won a $1000 gift card. Click http://win.now to claim",
        "Hi John, are we still meeting tomorrow at 10 for the project discussion?",
    ]
    for s in samples:
        vec = tfidf.transform([clean_text(s)])
        label = "SPAM" if fitted[best_name].predict(vec)[0] == 1 else "NOT SPAM"
        print(f"[{label}] {s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="spam.csv", help="path to Kaggle CSV")
    main(ap.parse_args().data)
