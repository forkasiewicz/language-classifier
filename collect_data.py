"""collect_data.py - downloads the raw data for our final project from Wikipedia.

For each of the 5 languages we:
  1. ask the language's Wikipedia for a list of RANDOM articles (MediaWiki API),
  2. download the plain-text extract of each article,
  3. cut the article into pieces of about 100 characters (at word boundaries),
  4. save everything to data/languages_raw.csv.

Uses only the Python standard library (urllib, json, csv, time) - no extra packages.
The MediaWiki API is free and public; we send a polite User-Agent and a short
pause between requests so we do not overload their servers.

Run with:   python collect_data.py
"""
import csv
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------- settings
LANGUAGES = {
    "pl": "Polish",
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
}
PIECES_PER_LANGUAGE = 150      # target per language (the task needs >= 100)
PIECE_LENGTH = 100             # characters, approximate
MIN_PIECE = 80                 # do not save pieces shorter than this
MAX_PIECE = 140                # do not save pieces longer than this
ARTICLES_TO_TRY = 60           # random articles per language (more than we need)
USER_AGENT = "Team8FinalProject/1.0 (student project; contact: school course)"

DATA_FILE = Path("data/languages_raw.csv")


def api_get(lang, params, retries=6):
    """One request to the MediaWiki API of the given language, returns a dict.

    If the server rate-limits us (HTTP 429 "Too Many Requests"), we wait and try
    again, up to `retries` times (the waiting gets longer every time).
    """
    params = dict(params, format="json")
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code in (429, 503) and attempt < retries - 1:
                wait = int(error.headers.get("Retry-After") or 0) or 2 ** attempt
                print(f"  rate limited (HTTP {error.code}), waiting {wait}s ...")
                time.sleep(wait)
            else:
                raise


def random_article_titles(lang, limit):
    """The titles of `limit` random articles (namespace 0 = normal articles)."""
    data = api_get(lang, {
        "action": "query",
        "list": "random",
        "rnnamespace": 0,      # only real articles, not "Help:" or "Template:" pages
        "rnlimit": limit,
    })
    return [page["title"] for page in data["query"]["random"]]


def article_extract(lang, title):
    """The plain text of one article ('' if it has no extract)."""
    data = api_get(lang, {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,      # plain text, no HTML, no wiki markup
        "titles": title,
    })
    pages = data["query"]["pages"]
    page = next(iter(pages.values()))
    return page.get("extract", "")


def clean_extract(text):
    """Remove reference marks like [1] and collapse whitespace to single spaces."""
    text = text.replace("[nb. 1]", " ").replace("[note 1]", " ")
    for marker in ("[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[7]", "[8]", "[9]", "[0]"):
        text = text.replace(marker, " ")
    # remove any remaining [number] or [letter] reference marks
    out = []
    skip = False
    for ch in text:
        if ch == "[":
            skip = True
        elif ch == "]" and skip:
            skip = False
        elif not skip:
            out.append(ch)
    text = "".join(out)
    return " ".join(text.split())          # collapse all whitespace


def cut_into_pieces(text, piece_length=PIECE_LENGTH):
    """Cut one article into pieces of about `piece_length` characters.

    We walk through the words and collect them until the piece reaches the
    target length, then start a new piece. This keeps pieces at word boundaries
    (never in the middle of a word).
    """
    pieces = []
    current = ""
    for word in text.split():
        if len(current) + len(word) + 1 > piece_length and current:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    # keep only pieces of a sane length
    return [p for p in pieces if MIN_PIECE <= len(p) <= MAX_PIECE]


def collect_language(lang, name):
    """Download random articles of one language and return its pieces."""
    rows = []
    titles = random_article_titles(lang, ARTICLES_TO_TRY)
    print(f"{name} ({lang}): {len(titles)} random articles found")
    for title in titles:
        if len(rows) >= PIECES_PER_LANGUAGE:
            break
        try:
            extract = article_extract(lang, title)
            time.sleep(0.3)               # be polite to the API
        except Exception as error:        # network hiccups should not stop us
            print(f"  skip '{title}': {error}")
            continue
        extract = clean_extract(extract)
        if len(extract) < 500:            # stubs are useless for us
            continue
        pieces = cut_into_pieces(extract)
        for piece in pieces:
            rows.append({"text": piece, "language": name, "article": title})
        if len(rows) % 50 < len(pieces):
            print(f"  '{title}': {len(pieces)} pieces (total {len(rows)})")
    return rows[:PIECES_PER_LANGUAGE]


def main():
    random.seed(0)                        # same random articles every run (mostly)
    all_rows = []
    for lang, name in LANGUAGES.items():
        rows = collect_language(lang, name)
        print(f"  -> {name}: {len(rows)} pieces")
        all_rows.extend(rows)

    DATA_FILE.parent.mkdir(exist_ok=True)
    with DATA_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["text", "language", "article"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved {len(all_rows)} rows to {DATA_FILE}")


if __name__ == "__main__":
    main()