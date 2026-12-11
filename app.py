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

from tools import LANGUAGES, build_features, build_vocab, latin_letters, letter_frequencies, load_data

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
            counter.update(latin_letters(text))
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


@st.cache_resource                              # train the models ONCE (classes 9+10)
def train_models(X, y):
    """Split the data the SAME way as keras_part.ipynb, train 3 models, return them."""
    idx_train, idx_test = train_test_split(
        np.arange(len(X)), test_size=0.25, random_state=0, stratify=y)
    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]

    # the scaler is important here: the letter shares are tiny numbers (0-0.15),
    # and without scaling the logistic regression's regularization cripples it
    # (63% instead of 91% - we measured both)
    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000),
    ).fit(X_train, y_train)
    mlp = make_pipeline(
        StandardScaler(),                       # networks/MLPs learn better with scaled inputs
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1500, random_state=0),
    ).fit(X_train, y_train)
    baseline = DummyClassifier(strategy="stratified", random_state=0).fit(X_train, y_train)  # "guess by class frequency"

    scores = {
        "logistic": accuracy_score(y_test, logistic.predict(X_test)),
        "mlp": accuracy_score(y_test, mlp.predict(X_test)),
        "baseline": accuracy_score(y_test, baseline.predict(X_test)),
    }
    return logistic, mlp, baseline, X_test, y_test, scores


@st.cache_data
def accuracy_by_length(texts, y, vocab):
    """Experiment (step 5 of the topic): how does accuracy change with the length of the text?

    Every model sees the SAME train/test split (the row indices), only the texts get shorter.
    """
    lengths = [10, 20, 50, 100]
    idx_train, idx_test = train_test_split(
        np.arange(len(texts)), test_size=0.25, random_state=0, stratify=y)
    accuracies = []
    for n in lengths:
        X_n = build_features([text[:n] for text in texts], vocab)   # cut every text to n characters
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(X_n.iloc[idx_train], y.iloc[idx_train])
        accuracies.append(model.score(X_n.iloc[idx_test], y.iloc[idx_test]))
    return lengths, accuracies


def chi_square_two_languages(counts_a, counts_b):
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
ax.boxplot([data[data["language"] == lang]["length"] for lang in LANGUAGES], showfliers=False)
ax.set_xticks(range(1, len(LANGUAGES) + 1))
ax.set_xticklabels(LANGUAGES)
ax.set_ylabel("length (characters)")
ax.set_title("Length of the text pieces, by language")
st.pyplot(fig)
plt.close(fig)

st.subheader("A statistical test: are the letter distributions really different?")
counts = letter_counts_by_language(data)
chi2_pe, p_pe, dof_pe = chi_square_two_languages(counts["Polish"], counts["English"])
chi2_fr, p_fr, dof_fr = chi_square_two_languages(counts["French"], counts["Spanish"])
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

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4. Our model")
st.markdown(f"""
**Input:** one row per piece of text — the share of each of the **{len(vocab)} letters**
in our vocabulary (a-z plus ą, ę, ó, ü, ñ, é...). **Output:** the language (5 classes).
Split: 75% training / 25% test, `random_state=0`, stratified (same split as the Keras notebook).
""")
logistic, mlp, baseline, X_test, y_test, scores = train_models(X, y)
col1, col2, col3 = st.columns(3)
col1.metric("Logistic regression", f"{scores['logistic']:.1%}")
col2.metric("MLP (neural network)", f"{scores['mlp']:.1%}")
col3.metric("Baseline (guess by frequency)", f"{scores['baseline']:.1%}")
st.markdown("""
**Why these models?** The features are the shares of the letters in the vocabulary.
A linear model needs its columns on a similar scale for the regularization to treat
them fairly - without the scaler the same logistic regression reaches only 63%,
with it: about 91%. The MLP can learn more complex combinations of letters.
The baseline answers with the most frequent class pattern - any real model must
beat it to be worth anything. **Metric: accuracy** - the share of pieces the model
names correctly.
""")

best_name = max(("logistic", "mlp"), key=lambda name: scores[name])
best_model = logistic if best_name == "logistic" else mlp
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion matrix — {best_name} (rows: true language, columns: prediction)")
plt.xticks(rotation=30, ha="right")
st.pyplot(fig)
plt.close(fig)
st.markdown("The diagonal (correct predictions) should be dark. The biggest mistakes are "
            "English and Polish traded with each other; Spanish is the hardest language "
            "(35 of 41 correct) - it gets confused mainly with French, as our hypothesis predicted.")

st.subheader("Experiment: how much text does the detector need?")
lengths, accuracies = accuracy_by_length(list(data["text"]), y, vocab)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(lengths, accuracies, "o-", color="seagreen")
ax.set_xlabel("length of the text (characters)")
ax.set_ylabel("test accuracy")
ax.set_title("Accuracy vs text length (logistic regression, same split)")
ax.set_xticks(lengths)
st.pyplot(fig)
plt.close(fig)
st.caption("Even 10 characters carry more signal than the baseline (52% vs 24%), "
           "but for reliable detection you need around 50-100 characters.")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    col1, col2 = st.columns(2)
    col1.metric(f"Keras network: {metric}", f"{keras_results['keras_score']:.1%}")
    col2.metric(f"{keras_results['sklearn_model']}: {metric}", f"{keras_results['sklearn_score']:.1%}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")
    st.markdown("Did the network beat the scikit-learn model? Is it overfitting? "
                "Look at the learning curve: if the validation line turns UP while the training dots keep going down, "
                "the network is memorising the training data.")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5. Try it yourself")
user_text = st.text_area("Type a sentence in any language (Polish, English, German, Spanish, French...):",
                         value="To zdanie zawiera zażółć, gęślą i jaźń, czyli wszystkie polskie znaki.",
                         height=80)
if user_text.strip():
    n_letters = len(latin_letters(user_text))
    if n_letters < 30:
        st.warning(f"Your text has only {n_letters} letters — our models were trained on pieces with at least 30. "
                   "The prediction will be unreliable.")
    freq = letter_frequencies(user_text)
    row = pd.DataFrame([[freq.get(ch, 0.0) for ch in vocab]], columns=vocab)
    probabilities = best_model.predict_proba(row)[0]
    classes = best_model.classes_ if hasattr(best_model, "classes_") else best_model[-1].classes_
    fig, ax = plt.subplots(figsize=(8, 3.5))
    order = np.argsort(probabilities)
    ax.barh([classes[i] for i in order], probabilities[order], color="mediumpurple")
    ax.set_xlabel("probability")
    ax.set_title(f"Our model thinks this text is: {classes[order][-1]}")
    ax.set_xlim(0, 1)
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Type something above to get a prediction.")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6. Is our result real?")
st.markdown("""
- **Limitations of our data:** Wikipedia is formal, encyclopaedic prose — real messages
  (chat, subtitles, social media) look different (no diacritics, emoji, slang).
  We only test 5 languages, the classes are not balanced (English 319 pieces, Spanish 164),
  and random articles can be about anything.
- **Limitations of our model:** it sees ONLY letter frequencies — no word order, no words.
  It cannot detect a language it has never been trained on. It also works worse on very
  short texts: 10 characters give only 52% accuracy (see the experiment above).
- **What surprised us:** we thought Polish, German and French would depend on their special
  letters (ą, ü, é...). We removed ALL diacritics from the data and retrained: accuracy fell
  only from 91% to 88%, and the model still recognises Polish written without diacritics.
  The ordinary letters (how often vowels, 'e', 'n', 's' appear) carry most of the signal.
  The second surprise: the neural network (MLP, 90%) did NOT beat the simple scaled logistic
  regression (91%) - with ~1 000 rows the simpler model is enough.
- **What the AI got wrong (and how we noticed):** the first version of the code used a plain
  `LogisticRegression` without the `StandardScaler` and reached only 63% - the confusion
  matrix showed it pushing almost every language into the English column. We noticed because
  the MLP scored ~90% and we could not explain such a gap. The cause: the letter shares are
  tiny numbers (0-0.15), so the regularisation punished the model far too hard; after scaling
  the columns the same model reaches 91%.
- **With more time we would:** add more languages, use letter *pairs* (bigrams) instead of
  single letters, and test on real chat messages.
""")