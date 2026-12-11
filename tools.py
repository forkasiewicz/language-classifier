"""tools.py - our data and our helper functions (final project, Team 8).

Two important functions:
  - load_data():          reads the raw data from data/ and cleans it (part C)
  - letter_frequencies(): the function the whole project is built on (part D+)
"""
import unicodedata

import pandas as pd

DATA_FILE = "data/languages_raw.csv"

# The 5 languages we compare (the order is used for the charts)
LANGUAGES = ["Polish", "English", "German", "Spanish", "French"]


def latin_letters(text):
    """The Latin letters of a text, lower case - the letters we actually count.

    Spaces, digits, punctuation and other scripts (Greek, Cyrillic...) are removed.
    """
    return [ch for ch in text.lower()
            if ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN")]


def letter_frequencies(text):
    """Return how often each letter appears in a text, as a share (0-1).

    Steps:
      1. lower case and keep Latin letters only (see latin_letters)
      2. count each letter
      3. divide every count by the total number of letters -> a share

    Returns a dictionary like {"a": 0.08, "b": 0.02, ...}.
    Letters with accents (ą, ü, ñ, é...) count as their own letters -
    that is exactly what makes Polish, German and French recognisable.
    An empty text returns an empty dictionary.
    """
    letters = latin_letters(text)                      # 1. lower case, Latin letters only
    if not letters:
        return {}
    counts = {}
    for ch in letters:                                # 2. count each letter
        counts[ch] = counts.get(ch, 0) + 1
    total = len(letters)                              # 3. shares, not raw counts
    return {ch: count / total for ch, count in counts.items()}


def build_vocab(texts):
    """Every Latin letter that appears in at least one text, sorted (a-z, ą, ü, ñ, ...).

    The vocabulary is the list of our model's columns: one column per letter.
    """
    vocab = set()
    for text in texts:
        vocab.update(letter_frequencies(text))
    return sorted(vocab)


def build_features(texts, vocab):
    """Turn every text into one row: the share of each letter of the vocabulary.

    A letter that does not appear in a text gets 0. The rows and columns are in
    the SAME order as in keras_part.ipynb, because both files call these two
    functions - that is how the website and the notebook see the same data.
    """
    rows = []
    for text in texts:
        freq = letter_frequencies(text)
        rows.append([freq.get(ch, 0.0) for ch in vocab])
    return pd.DataFrame(rows, columns=vocab)


def load_data():
    """Read the raw data, clean it, return one clean table (a DataFrame).

    The raw file data/languages_raw.csv was downloaded by collect_data.py from
    Wikipedia (random articles, cut into ~100-character pieces).
    One row = one piece of text.

    Cleaning steps (each one explained):
      1. read the raw CSV
      2. remove pieces that appear twice (the same text can come from two articles)
      3. remove whitespace at the ends and inside the text
      4. remove pieces with fewer than 30 letters after cleaning -
         a piece like "123 456" or a very short stub carries almost no signal
      5. add a column with the length of the text (in characters)
    """
    data = pd.read_csv(DATA_FILE)                          # 1. read the raw file
    data = data.drop_duplicates(subset="text")             # 2. same piece twice -> keep one
    data["text"] = data["text"].str.strip()                # 3. remove whitespace
    data["n_letters"] = data["text"].apply(lambda t: len(latin_letters(t)))
    data = data[data["n_letters"] >= 30]                   # 4. too few letters -> no signal
    data["length"] = data["text"].str.len()                # 5. new column: characters
    data = data.reset_index(drop=True)
    return data