import joblib
from email_spam_classifier import clean_text

model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

while True:
    text = input("\nPaste an email/message (or 'q' to quit): ")
    if text.lower() == "q":
        break
    pred = model.predict(tfidf.transform([clean_text(text)]))[0]
    print("-> SPAM" if pred == 1 else "-> NOT SPAM")