"""Title transformations shared by the three final clickbait classifiers."""

import re
import unicodedata

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def tokenize_title(title: str) -> list[str]:
    """Group Unicode letters, digits and combining marks, keeping internal apostrophes."""
    text = unicodedata.normalize("NFC", title.casefold()).replace("’", "'")
    words = []
    current = []
    for index, char in enumerate(text):
        if char.isalnum() or (current and unicodedata.category(char).startswith("M")):
            current.append(char)
        elif char == "'" and current and text[index + 1:index + 2].isalnum():
            current.append(char)
        elif current:
            words.append("".join(current))
            current.clear()
    if current:
        words.append("".join(current))
    return words


def normalize_char_text(title):
    return unicodedata.normalize("NFC", title.casefold()).replace("\u2019", "'")


class TitleStyleFeatures(TransformerMixin, BaseEstimator):
    """Language-independent writing statistics computed only from each title."""

    names = ["log_chars", "log_words", "uppercase_ratio", "digit_ratio",
             "exclamations", "questions", "dots", "brackets", "quotes",
             "currency", "unique_word_ratio", "log_mean_word_length",
             "number_word_ratio", "symbol_ratio", "has_ellipsis", "has_pipe"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = []
        for title in X:
            tokens = tokenize_title(title)
            chars, words = max(len(title), 1), max(len(tokens), 1)
            cased = sum(ch.lower() != ch.upper() for ch in title)
            result.append([
                np.log1p(len(title)), np.log1p(len(tokens)),
                sum(ch.isupper() for ch in title) / max(cased, 1),
                sum(ch.isdigit() for ch in title) / chars,
                min(title.count("!"), 10), min(title.count("?"), 10),
                min(title.count("."), 10), sum(title.count(ch) for ch in "()[]{}"),
                sum(title.count(ch) for ch in '\"“”'),
                sum(unicodedata.category(ch) == "Sc" for ch in title),
                len(set(tokens)) / words,
                np.log1p(sum(map(len, tokens)) / words),
                sum(any(ch.isdigit() for ch in token) for token in tokens) / words,
                sum(unicodedata.category(ch).startswith("S") for ch in title) / chars,
                float("..." in title or "…" in title), float("|" in title),
            ])
        return np.asarray(result, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names, dtype=object)


def preserve_title_case(title):
    return unicodedata.normalize("NFC", title).replace("\u2019", "'")


class TypographyFeatures(TransformerMixin, BaseEstimator):
    """Extra title-only features; the 16 original style features are kept separately."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for title in X:
            words = [w for w in title.split() if any(c.isalpha() for c in w)]
            n = max(len(words), 1)
            rows.append([
                sum(w.isupper() for w in words) / n,
                sum(w.istitle() for w in words) / n,
                sum(w.islower() for w in words) / n,
                bool(words and words[0].isupper()), bool(words and words[-1].isupper()),
                title.rstrip().endswith(("!", "?")), title.count(":"), title.count("-"),
                title.count("#"), title.count("*"), title.count("|"),
                max((len(m[0]) for m in re.finditer(r"[!?]+", title)), default=0),
            ])
        return np.asarray(rows, dtype=np.float32)


def float32_matrix(matrix):
    return matrix.astype(np.float32, copy=False)


def case_tfidf(preserve_case):
    normalize = preserve_title_case if preserve_case else normalize_char_text
    return TfidfVectorizer(analyzer="char_wb", preprocessor=normalize, ngram_range=(2, 5),
                           sublinear_tf=True, min_df=1, dtype=np.float32)


def dense_features(block_names):
    word_tfidf = TfidfVectorizer(
        tokenizer=tokenize_title, token_pattern=None, lowercase=False, ngram_range=(1, 2), min_df=1
    )
    blocks = {
        "word": make_pipeline(word_tfidf, FunctionTransformer(float32_matrix),
                              TruncatedSVD(n_components=96, random_state=42)),
        "char": make_pipeline(case_tfidf(False), TruncatedSVD(n_components=64, random_state=42)),
        "case": make_pipeline(case_tfidf(True), TruncatedSVD(n_components=64, random_state=42)),
        "style": TitleStyleFeatures(),
        "type": TypographyFeatures(),
    }
    return make_pipeline(FeatureUnion([(key, blocks[key]) for key in block_names]), StandardScaler())
