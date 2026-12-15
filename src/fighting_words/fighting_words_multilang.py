"""
Fighting words (Monroe, Colaresi & Quinn 2008: weighted log-odds with an
informative Dirichlet prior), run separately for each language:
the most distinctive words of each stance vs. all other stances.

- Requirements
pip install pandas numpy scikit-learn openpyxl stopwordsiso
Run command: python3 fighting_words_multilang.py
  reads data/newspapers_data/all_newspapers_with_stances.csv and writes
  data/newspapers_data/fighting_words.xlsx; use --csv / --out for other files

AI Disclosure use: the full script was designed by GrokBot
"""
import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import stopwordsiso
from sklearn.feature_extraction.text import CountVectorizer

# <repo>/data/newspapers_data, wherever the script is started from
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "newspapers_data"

TEXT_COL = "content"
LANG_COL = "lang"
STANCE_COL = "assumed_newspaper_stance"
LANG_CODES = {"English": "en", "Spanish": "es", "French": "fr", "Arabic": "ar"}

# The Guardian rows are English text but labelled "Spanish" in the CSV
LANG_FIX = {"The Guardian": "English"}

# Wire-agency / masthead / OCR tags that identify the outlet, not the stance.
# Add or remove freely.
EXTRA_STOPWORDS = {
    "English": {"guardian", "times", "said",  # + web-page boilerplate
                "comments", "promoted", "guidelines", "community", "enabled",
                "viewed", "paywalled", "subject", "content", "article", "link"},
    "Spanish": {"abc", "efe", "europa", "press", "vanguardia", "país", "público",
                "comentarios", "vídeos", "escribe"},
    "French": {"reuter", "reuters", "afp", "ats", "ap", "upi", "matin", "jdg", "gdl", "ii"},
    "Arabic": {"واس", "اخبارنا"},
}
TOKEN_RE = r"(?u)\b[^\W\d_]{2,}\b"

# ---------- preprocessing ----------
AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")  # tashkeel + tatweel


def normalize_arabic(t):
    t = AR_DIACRITICS.sub("", t)
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي")
    return t


def preprocess(text, lang):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"\\[nrt]", " ", text)   # literal "\n" left over from scraping
    text = text.lower()
    if lang == "Arabic":
        text = normalize_arabic(text)
    return text


def stopwords_for(lang):
    sw = set(stopwordsiso.stopwords(LANG_CODES[lang])) | EXTRA_STOPWORDS.get(lang, set())
    out = set()
    for w in sw:  # tokenize stopwords the same way as the text (e.g. "quelqu'un")
        out.update(re.findall(TOKEN_RE, preprocess(w, lang)))
    return sorted(out)


# ---------- fighting words ----------
def fighting_words(counts_a, counts_b, prior):
    """z-scores of the log-odds ratio, Monroe et al. (2008) eq. 22."""
    a0 = prior.sum()
    n_a, n_b = counts_a.sum(), counts_b.sum()
    log_odds_a = np.log((counts_a + prior) / (n_a + a0 - counts_a - prior))
    log_odds_b = np.log((counts_b + prior) / (n_b + a0 - counts_b - prior))
    delta = log_odds_a - log_odds_b
    variance = 1.0 / (counts_a + prior) + 1.0 / (counts_b + prior)
    return delta, delta / np.sqrt(variance)


def run_language(df_lang, lang, args):
    vectorizer = CountVectorizer(
        lowercase=False,                       # already lowercased in preprocess
        preprocessor=lambda t: preprocess(t, lang),
        stop_words=stopwords_for(lang),
        token_pattern=TOKEN_RE,  # letters of any script, 2+ chars
        min_df=args.min_df,
    )
    X = vectorizer.fit_transform(df_lang[TEXT_COL].fillna(""))
    words = vectorizer.get_feature_names_out()

    stances = sorted(df_lang[STANCE_COL].dropna().unique())
    counts = {s: np.asarray(X[(df_lang[STANCE_COL] == s).values].sum(axis=0)).ravel()
              for s in stances}
    total = sum(counts.values()).astype(float)

    # informative prior: background frequencies of this language, scaled to alpha0
    if args.prior == "informative":
        prior = total / total.sum() * args.alpha0
    else:                                       # uniform, like your original alpha=0.01
        prior = np.full(len(words), args.alpha)

    rows = []
    for s in stances:
        a = counts[s].astype(float)
        b = total - a                           # all other stances in this language
        delta, z = fighting_words(a, b, prior)
        res = pd.DataFrame({"language": lang, "stance": s, "word": words,
                            "count_stance": a.astype(int), "count_others": b.astype(int),
                            "log_odds_difference": delta, "z_score": z})
        rows.append(res.sort_values("z_score", ascending=False).head(args.top))
    return pd.concat(rows), X.shape[0], len(words)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=DATA_DIR / "all_newspapers_with_stances.csv")
    p.add_argument("--out", default=DATA_DIR / "fighting_words.xlsx")
    p.add_argument("--top", type=int, default=30, help="words per stance")
    p.add_argument("--min_df", type=int, default=5, help="drop words in fewer docs (OCR noise)")
    p.add_argument("--prior", choices=["informative", "uniform"], default="informative")
    p.add_argument("--alpha0", type=float, default=1000, help="informative prior strength")
    p.add_argument("--alpha", type=float, default=0.01, help="uniform prior per word")
    args = p.parse_args()

    df = pd.read_csv(args.csv, encoding="utf-8")
    for paper, lang in LANG_FIX.items():
        df.loc[df["newspaper"] == paper, LANG_COL] = lang
    all_results = []
    for lang, df_lang in df.groupby(LANG_COL):
        n_stances = df_lang[STANCE_COL].nunique()
        print(f"\n=== {lang}: {len(df_lang)} docs, "
              f"{df_lang[STANCE_COL].value_counts().to_dict()}")
        if n_stances < 2:
            print("  skipped: only one stance in this language, nothing to contrast")
            continue
        res, n_docs, n_words = run_language(df_lang.reset_index(drop=True), lang, args)
        print(f"  vocabulary: {n_words} words")
        for s, g in res.groupby("stance"):
            print(f"\n  Most distinctive words for '{s}' ({lang}):")
            print(g[["word", "z_score", "count_stance", "count_others"]]
                  .head(20).to_string(index=False))
        all_results.append(res)

    out = pd.concat(all_results)
    out.to_excel(args.out, sheet_name="fighting_words", index=False)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
