import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier

SEED = 42
MODELS = ["MultinomialNB", "BernoulliNB", "DecisionTree", "RandomForest"]


def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"(?<=\d)[,.](?=\d)", "", s)
    s = re.sub(r"\d+", " 0 ", s)
    s = re.sub(r"([!?])", r" \1 ", s)
    s = "".join(" " if (unicodedata.category(c)[0] == "P" and c not in "!?")
                or unicodedata.category(c) in ("Sm", "Sk") else c for c in s)
    return " ".join(s.split())


def load_and_split(path):
    df = pd.read_csv(path)[["title", "final_label"]]
    df.columns = ["text", "label"]
    df["clean_text"] = df["text"].map(clean_text)
    df = df[df["clean_text"] != ""]
    n_labels = df.groupby("clean_text")["label"].transform("nunique")
    df = df[n_labels == 1].drop_duplicates("clean_text").reset_index(drop=True)
    train, temp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=SEED)
    print("train / val / test:", len(train), len(val), len(test))
    return train, val, test


def make_vectorizers(feat):
    word = dict(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2)
    if feat == "count":
        return [CountVectorizer(**word)]
    if feat == "tfidf":
        return [TfidfVectorizer(**word, sublinear_tf=True)]
    return [TfidfVectorizer(**word, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                            sublinear_tf=True, max_features=100000)]


def fit_features(feat, texts):
    vecs = make_vectorizers(feat)
    return vecs, hstack([v.fit_transform(texts) for v in vecs]).tocsr()


def transform_features(vecs, texts):
    return hstack([v.transform(texts) for v in vecs]).tocsr()


def candidates():
    out = []
    for feat in ["count", "tfidf", "tfidf+char"]:
        for a in [0.05, 0.1, 0.3, 0.5, 1.0]:
            out.append(("MultinomialNB", feat, MultinomialNB(alpha=a)))
    for feat in ["count", "tfidf+char"]:
        for a in [0.05, 0.1, 0.3, 0.5, 1.0]:
            out.append(("BernoulliNB", feat, BernoulliNB(alpha=a)))
    for depth in [30, 60, None]:
        for leaf in [1, 2, 5]:
            for cw in [None, "balanced"]:
                out.append(("DecisionTree", "count",
                            DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                                   class_weight=cw, random_state=SEED)))
    for mf in ["sqrt", 0.05]:
        for leaf in [1, 2]:
            for cw in [None, "balanced_subsample"]:
                out.append(("RandomForest", "count",
                            RandomForestClassifier(n_estimators=300, max_features=mf,
                                                   min_samples_leaf=leaf, class_weight=cw,
                                                   n_jobs=-1, random_state=SEED)))
    return out


def fit_predict(feat, model, train_texts, train_labels, test_texts):
    vecs, X = fit_features(feat, train_texts)
    m = clone(model).fit(X, train_labels)
    return m.predict(transform_features(vecs, test_texts))


def tune(train, val):
    feats = {}
    for feat in ["count", "tfidf", "tfidf+char"]:
        vecs, Xtr = fit_features(feat, train["clean_text"])
        feats[feat] = (Xtr, transform_features(vecs, val["clean_text"]))

    best = {}
    for name, feat, model in candidates():
        Xtr, Xva = feats[feat]
        pred = clone(model).fit(Xtr, train["label"]).predict(Xva)
        f1 = f1_score(val["label"], pred, average="macro")
        if name not in best or f1 > best[name][2]:
            best[name] = (feat, model, f1)
    for name in MODELS:
        feat, model, f1 = best[name]
        params = {k: v for k, v in model.get_params().items()
                  if k in ["alpha", "max_depth", "min_samples_leaf", "class_weight", "max_features"]}
        print(f"best {name}: feature={feat} {params} val_F1={f1:.4f}")
    return best


DATA_PATH = "Final_data.csv"


def main():
    train, val, test = load_and_split(DATA_PATH)
    best = tune(train, val)

    trainval = pd.concat([train, val])
    texts, labels = trainval["clean_text"].values, trainval["label"].values
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = []
    for name in MODELS:
        feat, model, val_f1 = best[name]
        pred = fit_predict(feat, model, texts, labels, test["clean_text"])
        test_f1 = f1_score(test["label"], pred, average="macro")
        cv = [f1_score(labels[va], fit_predict(feat, model, texts[tr], labels[tr], texts[va]),
                       average="macro") for tr, va in kf.split(texts, labels)]
        rows.append({"model": name, "feature": feat, "val_f1": round(val_f1, 4),
                     "cv5_mean": round(np.mean(cv), 4), "cv5_std": round(np.std(cv), 4),
                     "test_f1": round(test_f1, 4)})

    results = pd.DataFrame(rows).set_index("model")
    results.to_csv("results.csv")
    print("\nMacro-F1")
    print(results.to_string())


if __name__ == "__main__":
    main()
