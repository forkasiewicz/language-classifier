"""app.py - our final project website: "Which language is this? A detector built from letters".

Team 8 (Kacper, Oskar, Itan) - Introduction to Python and Machine Learning.
Run it on your computer with:   streamlit run app.py

The six sections are the six parts of our 10-minute presentation - top to bottom.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools import LANGUAGES, build_features, build_vocab, letter_frequencies, load_data

st.set_page_config(page_title="Which language is this?")


# ---------------------------------------------------------------- data and features
@st.cache_data                                   # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_data
def get_vocab(texts):
    return build_vocab(texts)


@st.cache_data
def letter_counts_by_language(data):
    """Raw letter counts (not shares) for every language - used by the chi-square test."""
    counts = {}
    for language in LANGUAGES:
        counter = Counter()
        for text in data[data["language"] == language]["text"]:
            counter.update(ch for ch in text.lower() if ch.isalpha())
        counts[language] = counter
    return counts


@st.cache_data
def letter_shares(data):
    """Share of every letter in every language (for the charts)."""
    shares = {}
    for language, counter in letter_counts_by_language(data).items():
        total = sum(counter.values())
        shares[language] = {ch: count / total for ch, count in counter.items()}
    return shares


def chi_square_two_languages(counts_a, counts_b, lang_a, lang_b):
    """Chi-square test: are the letter distributions of two languages different?

    H0: the share of every letter is the same in both languages.
    Letters that are very rare together (fewer than 10 occurrences in both texts
    put together) are merged into "other" - the test needs enough counts per cell.
    """
    letters = sorted(set(counts_a) | set(counts_b))
    keep = [ch for ch in letters if counts_a[ch] + counts_b[ch] >= 10]
    other_a = sum(counts_a[ch] for ch in letters if ch not in keep)
    other_b = sum(counts_b[ch] for ch in letters if ch not in keep)
    table = [[counts_a[ch], counts_b[ch]] for ch in keep]
    if other_a + other_b > 0:
        table.append([other_a, other_b])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return chi2, p, dof


# ---------------------------------------------------------------- the page
data = get_data()
y = data["language"]
vocab = get_vocab(list(data["text"]))
X = build_features(list(data["text"]), vocab)

st.title("Which language is this? A detector built from letters")
st.caption("Final project · Introduction to Python and ML · Team 8: Kacper, Oskar, Itan")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1. Our question")
st.markdown("""
**Question:** Can we recognise the language of a text only from how often each letter
appears in it — no dictionaries, no words, no context?

**What we expected (our hypothesis, written in the README on 2026-12-11, before we looked at the data):**
Polish should be the easiest language (its letters ą, ę, ó, ź, ż are very distinctive, > 90% accuracy),
French and Spanish should be the hardest pair (they share most letters), and shorter texts
(10–20 characters) should be much harder than ~100-character pieces.
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2. Our data")
st.markdown("""
**Where it comes from:** plain-text extracts of **random Wikipedia articles** in 5 languages
(Polish, English, German, Spanish, French), downloaded with the official MediaWiki API
by our script `collect_data.py`. Every article was cut into **pieces of ~100 characters**
at word boundaries. The raw file is `data/languages_raw.csv`.

**What we had to clean (see `load_data()` in `tools.py`):**
- pieces that appeared **twice** (the same text in two articles) → removed,
- pieces with **fewer than 30 letters** after cleaning (numbers, stubs — almost no signal) → removed,
- whitespace collapsed.
""")
st.write(f"{len(data)} rows, {data.shape[1]} columns, {len(vocab)} different letters in our vocabulary")
st.dataframe(data.head(10))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3. What the data shows")

st.subheader("Descriptive statistics")
st.dataframe(data.groupby("language")["length"].describe().round(1).reindex(LANGUAGES))
st.caption("`length` = number of characters in the piece. Count per language: "
           + ", ".join(f"{lang}: {n}" for lang, n in data["language"].value_counts().reindex(LANGUAGES).items()))

st.subheader("Letter frequencies (our chart that changes with a widget)")
shares = letter_shares(data)
language = st.selectbox("Choose a language", LANGUAGES)
top_n = st.slider("Show the top N letters", 5, 25, 10)
top_letters = sorted(shares[language].items(), key=lambda item: -item[1])[:top_n]
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar([ch for ch, _ in top_letters], [share for _, share in top_letters], color="steelblue")
ax.set_xlabel("letter")
ax.set_ylabel("share of all letters in this language")
ax.set_title(f"The {top_n} most frequent letters in {language} (Wikipedia pieces)")
ax.tick_params(axis="x", labelsize=14)
st.pyplot(fig)
plt.close(fig)

st.subheader("The 5 most typical letters of each language")
st.markdown("A letter is *typical* for a language if it appears **more** here than in the pooled text of all 5 languages.")
pooled = Counter()
for counter in letter_counts_by_language(data).values():
    pooled.update(counter)
pooled_total = sum(pooled.values())
fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), sharey=True)
for ax, lang in zip(axes, LANGUAGES):
    total = sum(shares[lang].values())
    typical = sorted(shares[lang].items(),
                     key=lambda item: -(item[1] - pooled[item[0]] / pooled_total))[:5]
    ax.bar([ch for ch, _ in typical],
           [share - pooled[ch] / pooled_total for ch, share in typical],
           color="darkorange")
    ax.set_title(lang)
    ax.tick_params(axis="x", labelsize=13)
axes[0].set_ylabel("share minus the pooled share")
fig.suptitle("Letters that are over-represented compared with all 5 languages together", y=1.05)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("How long are our pieces?")
fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot([data[data["language"] == lang]["length"] for lang in LANGUAGES],
           labels=LANGUAGES, showfliers=False)
ax.set_ylabel("length (characters)")
ax.set_title("Length of the text pieces, by language")
st.pyplot(fig)
plt.close(fig)

st.subheader("A statistical test: are the letter distributions really different?")
counts = letter_counts_by_language(data)
chi2_pe, p_pe, dof_pe = chi_square_two_languages(counts["Polish"], counts["English"], "Polish", "English")
chi2_fr, p_fr, dof_fr = chi_square_two_languages(counts["French"], counts["Spanish"], "French", "Spanish")
st.markdown(f"""
**Chi-square test** (letters × language, rare letters merged into "other").

*Polish vs English.* H₀: the share of every letter is the same in Polish and English.
χ² = {chi2_pe:.0f}, degrees of freedom = {dof_pe}, **p-value ≈ {p_pe:.2e}**.
Since p is far below 0.05, we reject H₀: Polish and English really do use their letters
in different proportions — the letter frequencies carry real information about the language.

*French vs Spanish.* H₀: the same idea for French and Spanish.
χ² = {chi2_fr:.0f}, **p-value ≈ {p_fr:.2e}** — the difference is statistically significant too,
but (as you will see in the model below) it is much *smaller* than Polish–English,
because the two languages share most of their letters.
""")
