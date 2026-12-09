"""Train the selected Linear SVM, RBF SVM and XGBoost from YouTube titles."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .data_preparation import DEFAULT_CSV, describe, read_titles, split_by_channel
from .features import case_tfidf, dense_features


MODELS = ("linear_svm", "rbf_svm", "xgboost")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "artifacts"


def make_model(name):
    if name == "linear_svm":
        features = case_tfidf(False)
        model = LinearSVC(C=0.03, class_weight="balanced", max_iter=20000, random_state=42)
    elif name == "rbf_svm":
        features = dense_features(("char", "case", "style", "type"))
        model = SVC(C=3, gamma=0.0025, kernel="rbf", cache_size=180)
    elif name == "xgboost":
        features = dense_features(("word", "char", "style", "type", "case"))
        model = XGBClassifier(max_depth=4, n_estimators=300, learning_rate=0.1,
                              tree_method="hist", n_jobs=4, random_state=42, eval_metric="logloss")
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("features", features), ("model", model)])


def predict(pipeline, titles):
    matrix = pipeline["features"].transform(titles)
    model = pipeline["model"]
    if isinstance(model, XGBClassifier):
        scores = model.predict(matrix, output_margin=True)
    else:
        scores = model.decision_function(matrix)
    # All three models selected a decision threshold of zero on grouped cross-validation.
    return (scores > 0).astype(int)


def train(parts, names, output):
    train_set, validation, test = (parts[key] for key in ("train", "validation", "test"))
    development = pd.concat([train_set, validation], ignore_index=True)
    results = []
    output.mkdir(parents=True, exist_ok=True)
    for split, fit, held in (("validation", train_set, validation), ("test", development, test)):
        for name in names:
            print(f"Fitting {name} on {len(fit)} titles for {split} ...", flush=True)
            pipeline = make_model(name).fit(fit.title, fit.final_label)
            pred = predict(pipeline, held.title)
            tn, fp, fn, tp = confusion_matrix(held.final_label, pred, labels=[0, 1]).ravel()
            results.append({"model": name, "split": split, "fit_rows": len(fit), "held_rows": len(held),
                            "accuracy": accuracy_score(held.final_label, pred),
                            "macro_f1": f1_score(held.final_label, pred, average="macro"),
                            "true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp})
            if split == "test":
                target = output / f"{name}.joblib"
                with NamedTemporaryFile(dir=output, suffix=".joblib.tmp", delete=False) as handle:
                    temp = Path(handle.name)
                try:
                    joblib.dump(pipeline, temp, compress=3)
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
    summary = pd.DataFrame(results)
    filename = f"{names[0]}_metrics.csv" if len(names) == 1 else "metrics.csv"
    summary.to_csv(output / filename, index=False)
    print(summary.to_string(index=False, float_format="{:.4f}".format))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", choices=MODELS, help="Train one model; defaults to all three.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eda-only", action="store_true", help="Print EDA and split summaries, then exit.")
    mode.add_argument("--predict", metavar="TITLE", help="Predict with a model saved in --output.")
    args = parser.parse_args()
    with threadpool_limits(limits=4, user_api="blas"):
        if args.predict is not None:
            if args.model is None:
                parser.error("--predict requires --model")
            pipeline = joblib.load(args.output / f"{args.model}.joblib")
            print("clickbait" if predict(pipeline, [args.predict])[0] else "non-clickbait")
            return
        raw = read_titles(args.data)
        parts = split_by_channel(raw)
        describe(raw, parts)
        if not args.eda_only:
            train(parts, (args.model,) if args.model else MODELS, args.output)


if __name__ == "__main__":
    main()
