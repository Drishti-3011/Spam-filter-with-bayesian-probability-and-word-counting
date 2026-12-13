# Bayesian Spam Email Filter

A command-line spam email classifier built from scratch using the **Multinomial Naive Bayes** algorithm and word-frequency counts.

## Features
- Lowercase word tokenization and punctuation/number removal.
- Class prior probabilities and word likelihoods.
- Laplace smoothing to handle unseen words.
- Spam / ham classification using log posterior scores.
- Accuracy and confusion matrix evaluation.
- Interactive command-line email checker.
- Unit tests using Python's built-in `unittest`.

## Project structure
```text
Bayesian_Spam_Filter/
├── data/
│   └── emails.csv
├── main.py
├── test_spam_filter.py
├── requirements.txt
└── README.md
```

## Requirements
- Python 3.10 or newer
- No third-party packages required

## Run in VS Code
1. Open this folder in VS Code.
2. Open Terminal → New Terminal.
3. Run:
   ```bash
   python main.py
   ```
4. Type an email message when prompted. Type `quit` to exit.

If `python` does not work on Windows, try `py main.py`.

## Run tests
```bash
python -m unittest -v
```

## Dataset
`data/emails.csv` is a small, illustrative, labelled dataset for demonstrating the algorithm. It is not a production-grade or statistically representative email corpus. For a stronger evaluation, replace it with a larger labelled dataset while keeping the columns `text` and `label` (`spam` or `ham`).

## Algorithm
For each class, the model calculates a prior probability. For each token it calculates a smoothed likelihood:

`P(word | class) = (count(word, class) + alpha) / (total_words_in_class + alpha * vocabulary_size)`

The log posterior score is the log prior plus the sum of log likelihoods for the message tokens. The class with the larger score is selected. Logarithms avoid numerical underflow when multiplying many small probabilities.
