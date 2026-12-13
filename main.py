"""Naive Bayes spam email classifier using word counts and Laplace smoothing."""
import csv
import math
import re
import argparse
from collections import Counter
from pathlib import Path

TOKEN_PATTERN = re.compile(r"[a-z]+")

def tokenize(text):
    """Return lowercase alphabetic word tokens from an email."""
    return TOKEN_PATTERN.findall(text.lower())

class NaiveBayesSpamClassifier:
    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be greater than zero")
        self.alpha = alpha
        self.class_counts = Counter()
        self.word_counts = {"spam": Counter(), "ham": Counter()}
        self.total_words = Counter()
        self.vocabulary = set()
        self.trained = False

    def fit(self, emails, labels):
        if len(emails) != len(labels) or not emails:
            raise ValueError("emails and labels must have the same non-zero length")
        self.class_counts.clear()
        self.word_counts = {"spam": Counter(), "ham": Counter()}
        self.total_words.clear()
        self.vocabulary.clear()

        for email, label in zip(emails, labels):
            label = label.lower().strip()
            if label not in ("spam", "ham"):
                raise ValueError("Labels must be 'spam' or 'ham'")
            words = tokenize(email)
            self.class_counts[label] += 1
            self.word_counts[label].update(words)
            self.total_words[label] += len(words)
            self.vocabulary.update(words)

        self.trained = True
        return self

    def predict_log_scores(self, email):
        if not self.trained:
            raise RuntimeError("Train the classifier before predicting")
        scores = {}
        total_emails = sum(self.class_counts.values())
        vocab_size = max(len(self.vocabulary), 1)
        for label in ("spam", "ham"):
            prior = self.class_counts[label] / total_emails
            score = math.log(prior) if prior else float("-inf")
            denominator = self.total_words[label] + self.alpha * vocab_size
            for word in tokenize(email):
                numerator = self.word_counts[label][word] + self.alpha
                score += math.log(numerator / denominator)
            scores[label] = score
        return scores

    def predict(self, email):
        scores = self.predict_log_scores(email)
        return max(scores, key=scores.get)

    def predict_proba(self, email):
        scores = self.predict_log_scores(email)
        highest = max(scores.values())
        exp_scores = {k: math.exp(v - highest) for k, v in scores.items()}
        total = sum(exp_scores.values())
        return {k: v / total for k, v in exp_scores.items()}

def load_dataset(path):
    emails, labels = [], []
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            emails.append(row["text"])
            labels.append(row["label"])
    return emails, labels

def evaluate(model, emails, labels):
    predictions = [model.predict(email) for email in emails]
    correct = sum(p == y for p, y in zip(predictions, labels))
    accuracy = correct / len(labels) if labels else 0.0
    # Rows are actual labels; columns are predicted labels.
    matrix = {
        "spam": {"spam": 0, "ham": 0},
        "ham": {"spam": 0, "ham": 0},
    }
    for actual, predicted in zip(labels, predictions):
        matrix[actual][predicted] += 1
    return accuracy, matrix

def train_test_split(emails, labels, test_ratio=0.25):
    """Deterministic split that keeps the last portion as test data."""
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    split = max(1, int(len(emails) * (1 - test_ratio)))
    split = min(split, len(emails) - 1)
    return emails[:split], labels[:split], emails[split:], labels[split:]

def main():
    parser = argparse.ArgumentParser(description="Naive Bayes spam email classifier")
    parser.add_argument("--data", default=str(Path(__file__).parent / "data" / "emails.csv"),
                        help="Path to CSV dataset with text,label columns")
    args = parser.parse_args()

    emails, labels = load_dataset(args.data)
    train_x, train_y, test_x, test_y = train_test_split(emails, labels)
    model = NaiveBayesSpamClassifier(alpha=1.0).fit(train_x, train_y)

    accuracy, matrix = evaluate(model, test_x, test_y)
    print("\n=== Model Evaluation ===")
    print(f"Accuracy: {accuracy:.2%}")
    print("Confusion Matrix (actual rows / predicted columns):")
    print("              Predicted spam  Predicted ham")
    print(f"Actual spam       {matrix['spam']['spam']:>5}          {matrix['spam']['ham']:>5}")
    print(f"Actual ham        {matrix['ham']['spam']:>5}          {matrix['ham']['ham']:>5}")

    print("\n=== Email Spam Checker ===")
    print("Enter an email message. Type 'quit' to exit.")
    while True:
        try:
            message = input("\nEmail: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if message.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if not message:
            print("Please enter some email text.")
            continue
        prediction = model.predict(message)
        probabilities = model.predict_proba(message)
        print(f"Classification: {prediction.upper()}")
        print(f"Spam probability: {probabilities['spam']:.2%}")
        print(f"Non-spam probability: {probabilities['ham']:.2%}")

if __name__ == "__main__":
    main()
