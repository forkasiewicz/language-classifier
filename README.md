# Which language is this? A detector built from letters

**Final project · Introduction to Python and Machine Learning · Team 8**

Team members: **Kacper Forkasiewicz, Oskar Jabłoński, Itan Cotin**

Website: **https://language-classifier-ku.streamlit.app**

[![tests](https://github.com/forkasiewicz/language-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/forkasiewicz/language-classifier/actions/workflows/tests.yml)
[![app check](https://github.com/forkasiewicz/language-classifier/actions/workflows/app-check.yml/badge.svg)](https://github.com/forkasiewicz/language-classifier/actions/workflows/app-check.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://language-classifier-ku.streamlit.app)

---

## A. Our question and our hypothesis

**Question:** Can we recognise the language of a text only from how often each letter
appears in it — without knowing anything else about the text?

We test this on 5 languages: **Polish, English, German, Spanish and French**, using
short pieces of text (~100 characters).

**Our hypothesis (written before we looked at any data — GitHub saves the date of this commit):**

1. Languages with very distinctive letters should be easy to recognise. We expect
   **Polish** (ą, ę, ó, ź, ż, sz…) to be the easiest, and we expect the detector to
   recognise it with **> 90% accuracy** on ~100-character pieces.
2. **Closely related languages should be harder.** French and Spanish share most of
   their letter inventory, so we expect them to be the pair that gets confused most
   often, and to have **lower accuracy** than the other languages.
3. **Less text = worse detection.** We expect accuracy to drop strongly when the
   pieces are shorter (10–20 characters), because a short piece may not contain the
   rare letters that give the language away.
4. A simple **logistic regression** on letter frequencies should already work well;
   a neural network may help a little, but probably not dramatically on ~750 rows.

## B. Our data

**Source:** plain-text extracts of random Wikipedia articles, downloaded with the
official MediaWiki API (`https://<lang>.wikipedia.org/w/api.php`) — one article set per
language: `pl`, `en`, `de`, `es`, `fr`. No scraping of websites that forbid it; the
API is free and public.

**How we collected it:** the script `collect_data.py` (run by the team on
2026-12-11) asks each language's Wikipedia for a list of random articles, downloads
their plain-text extracts, cuts each article into pieces of about 100 characters
(at word boundaries), and saves everything to `data/languages_raw.csv`.
The script records which article each piece came from (`article` column).

**Raw file:** `data/languages_raw.csv` — columns: `text`, `language`, `article`.
Target: **at least 100 pieces per language** (the script aims for ~150 to leave
room for cleaning). Each piece is ~80–140 characters.

**Cleaning** (see `load_data()` in `tools.py`): remove duplicate pieces, remove
pieces that are too short after removing non-letter characters (< 30 letters —
too little signal), collapse whitespace.

## C–I. What the project contains

| File | What it is |
|---|---|
| `app.py` | the website (Streamlit) — sections 1–6 of our presentation |
| `tools.py` | `load_data()` (cleaning) and `letter_frequencies()` (our own function) |
| `collect_data.py` | the script that downloaded the data from Wikipedia |
| `keras_part.ipynb` | part I: our Keras network (runs locally/Colab, NOT on the website) |
| `data/languages_raw.csv` | the raw data |
| `results/` | made by `keras_part.ipynb`: learning curve, scores, saved model |
| `requirements.txt` | packages for the website (no tensorflow — too big for the free server) |

**Our model (part F):** logistic regression and an MLP classifier on letter-frequency
features, with a `DummyClassifier` baseline, evaluated by **accuracy** on a 75/25
train/test split (`random_state=0`, stratified).

**Statistical test (part E):** chi-square test — are the letter distributions of two
languages really different? (Polish vs English, and French vs Spanish.)

**Keras network (part I):** dense network, `Dense(5, activation="softmax")` output
(5 languages), loss `sparse_categorical_crossentropy`, metric `accuracy`, trained on
the same train/test split as the website model.

## Who did what

| Person | Role |
|---|---|
| **Kacper Forkasiewicz** | GitHub repo, data collection script (`collect_data.py`), `tools.py` |
| **Oskar Jabłoński** | exploring + charts + statistical test, website sections 1–3 |
| **Itan Cotin** | models (part F), Keras notebook (part I), deployment |

*(all three of us worked on testing, the presentation and the "Try it yourself" section)*

## How to run it

```bash
# 1. install the packages (once)
pip install -r requirements.txt

# 2. run the website
streamlit run app.py

# 3. (optional) re-collect the data yourself — needs internet
python collect_data.py

# 4. (optional) re-train the Keras network — needs tensorflow (pip install tensorflow)
#    open keras_part.ipynb and Run All
```

**Deployment:** share.streamlit.io → sign in with GitHub → create app from this
repository → branch `main`, file `app.py`, Python 3.12.

## Results so far (11.12.2026)

- 1 077 clean pieces of text, 5 languages, 59 letters in the vocabulary.
- Logistic regression with StandardScaler: **91.1%** test accuracy
  (without the scaler: 63%; baseline: ~19%). MLP: 89.6%.
- Keras network (5-class softmax): **91.1%** - a tie with the logistic regression.
- Chi-square: the letter distributions of all language pairs differ significantly
  (p < 1e-200 for Polish-English and French-Spanish).
- Accuracy by text length: 52% at 10 characters, 91% at 100.
- Removing all diacritics costs only 3 points (91% -> 88%).

## A note on AI tools

AI tools were allowed and used in this project. Every team member can explain every
line of the code; decisions (which test, which model, which threshold, how we cut the
text) are explained on the website in section 6 ("Is our result real?").