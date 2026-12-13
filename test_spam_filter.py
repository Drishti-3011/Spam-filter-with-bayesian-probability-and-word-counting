import unittest
from main import tokenize, NaiveBayesSpamClassifier

class SpamFilterTests(unittest.TestCase):
    def setUp(self):
        self.model = NaiveBayesSpamClassifier().fit(
            ["win free money now", "claim your prize", "meeting at noon", "project meeting notes"],
            ["spam", "spam", "ham", "ham"]
        )

    def test_tokenize_lowercase(self):
        self.assertEqual(tokenize("FREE Money 123!"), ["free", "money"])

    def test_spam_prediction(self):
        self.assertEqual(self.model.predict("win free prize"), "spam")

    def test_ham_prediction(self):
        self.assertEqual(self.model.predict("project meeting"), "ham")

    def test_probabilities_sum_to_one(self):
        probs = self.model.predict_proba("free offer")
        self.assertAlmostEqual(sum(probs.values()), 1.0)

if __name__ == "__main__":
    unittest.main()
