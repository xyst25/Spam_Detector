import csv
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

SPAM = [
    "Congratulations! You have won a free iPhone, click here to claim",
    "URGENT: your bank account is blocked, verify your KYC now",
    "Win cash prizes worth 50000, reply YES to enter",
    "Get a loan approved instantly with no documents, apply now",
    "You are selected for a lucky draw, send your OTP to claim",
    "Limited offer! Buy one get one free, click the link today",
    "Earn 5000 daily working from home, join now",
    "Your electricity will be disconnected tonight, call this number",
    "Claim your free recharge before it expires",
    "Double your money in 7 days with guaranteed returns",
    "Dear customer, your reward points expire today, redeem now",
    "Free entry in our weekly contest, text WIN to join",
]

HAM = [
    "Are we still meeting for lunch tomorrow?",
    "I will reach home by 8, keep dinner ready",
    "Can you send me the notes from today's class?",
    "Happy birthday! Have a wonderful year ahead",
    "The meeting has been moved to 3 pm",
    "Please call me when you are free",
    "I got my bike serviced today, it runs well now",
    "Don't forget to bring your ID card",
    "Thanks for your help with the project",
    "Mom asked if you want tea",
    "Your package was left with the security guard",
    "Let's watch the match together on Sunday",
]


def load_data(path=None):
    """Use a CSV with 'label' (spam/ham) and 'text' columns, or the sample data."""
    if path is None:
        return SPAM + HAM, ["spam"] * len(SPAM) + ["ham"] * len(HAM)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["label"] for r in rows]


def build_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), MultinomialNB(alpha=0.5))


def main():
    texts, labels = load_data(sys.argv[1] if len(sys.argv) > 1 else None)

    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = build_model().fit(x_train, y_train)
    predicted = model.predict(x_test)
    print(f"Test accuracy: {accuracy_score(y_test, predicted):.0%}")
    print(classification_report(y_test, predicted, zero_division=0))

    # Retrain on all the data before using the model
    model = build_model().fit(texts, labels)
    spam_column = list(model.classes_).index("spam")

    print("Type a message to check it (q to quit).")
    while True:
        message = input("\nMessage: ").strip()
        if message.lower() == "q":
            break
        if not message:
            continue
        chance = model.predict_proba([message])[0][spam_column]
        verdict = "SPAM" if chance >= 0.5 else "Not spam"
        print(f"{verdict} (spam score: {chance:.0%})")


if __name__ == "__main__":
    main()
