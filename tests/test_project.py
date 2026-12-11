"""tests/test_project.py - our automatic tests (GitHub Actions runs them on every push).

They protect the things that would silently break the project:
the letter function, the cleaning rules, the data minimums from the assignment,
the feature matrix and the model.
"""
import json
from pathlib import Path

import numpy as np

from tools import LANGUAGES, build_features, build_vocab, latin_letters, letter_frequencies, load_data


def test_letter_frequencies_shares():
    freq = letter_frequencies("aaA b")
    assert abs(freq["a"] - 0.75) < 1e-9          # "aaA" -> three a's, lower-cased
    assert abs(freq["b"] - 0.25) < 1e-9
    assert abs(sum(freq.values()) - 1.0) < 1e-9  # the shares add up to 1


def test_letter_frequencies_empty_text():
    assert letter_frequencies("123 !!! ") == {}  # no letters at all


def test_latin_letters_ignore_other_scripts():
    assert latin_letters("Привет世界 abc") == ["a", "b", "c"]
    assert latin_letters("Zażółć") == ["z", "a", "ż", "ó", "ł", "ć"]   # Polish letters stay


def test_every_language_has_enough_rows():
    data = load_data()
    counts = data["language"].value_counts()
    for language in LANGUAGES:
        assert counts[language] >= 100, f"{language} has only {counts[language]} pieces"


def test_cleaning_rules_hold():
    data = load_data()
    assert data["text"].is_unique                                  # no piece twice
    assert (data["n_letters"] >= 30).all()                        # nothing too short
    assert data["length"].between(80, 140).all()                  # pieces of a sane length


def test_feature_rows_are_shares():
    data = load_data()
    vocab = build_vocab(list(data["text"]))
    X = build_features(list(data["text"]), vocab)
    assert X.shape == (len(data), len(vocab))
    row_sums = X.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-9)                  # every row sums to 1
    assert (X >= 0).all().all() and (X <= 1).all().all()


def test_model_beats_baseline():
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data = load_data()
    vocab = build_vocab(list(data["text"]))
    X = build_features(list(data["text"]), vocab)
    y = data["language"]
    idx_train, idx_test = train_test_split(np.arange(len(X)), test_size=0.25,
                                           random_state=0, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(X.iloc[idx_train], y.iloc[idx_train])
    baseline = DummyClassifier(strategy="stratified", random_state=0).fit(X.iloc[idx_train], y.iloc[idx_train])
    assert accuracy_score(y.iloc[idx_test], model.predict(X.iloc[idx_test])) > \
           accuracy_score(y.iloc[idx_test], baseline.predict(X.iloc[idx_test]))


def test_keras_results_saved():
    results_file = Path("results/keras_results.json")
    assert results_file.exists(), "run keras_part.ipynb - it saves results/keras_results.json"
    results = json.loads(results_file.read_text())
    assert results["metric"] == "accuracy"
    assert 0.0 <= results["keras_score"] <= 1.0