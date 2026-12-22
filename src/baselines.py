"""TF-IDF baselines (Logistic Regression, Linear SVM, Naive Bayes) with stratified k-fold CV.

The TF-IDF vectoriser lives *inside* each pipeline, so it is re-fitted on every training
fold only. This avoids leaking test-fold vocabulary into training.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, lowercase=True, strip_accents="unicode"
    )


def make_models(tune: bool = False, seed: int = 42, inner_folds: int = 3) -> dict:
    """Return {name: estimator}. With tune=True each model is wrapped in a GridSearchCV
    (nested CV: the grid search runs inside every outer training fold)."""
    specs = {
        "LogReg": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
            {"clf__C": [0.1, 1, 10]},
        ),
        "LinearSVM": (
            LinearSVC(class_weight="balanced", random_state=seed),
            {"clf__C": [0.1, 1, 10]},
        ),
        "NaiveBayes": (MultinomialNB(), {"clf__alpha": [0.1, 0.5, 1.0]}),
        # Complement NB is designed for imbalanced text classification; plain NB tends to
        # collapse onto the majority class on the multi-class tasks.
        "ComplementNB": (ComplementNB(), {"clf__alpha": [0.1, 0.5, 1.0]}),
    }
    models = {}
    for name, (clf, grid) in specs.items():
        pipe = Pipeline([("tfidf", _tfidf()), ("clf", clf)])
        if tune:
            inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
            pipe = GridSearchCV(pipe, grid, cv=inner, scoring="f1_macro", n_jobs=-1)
        models[name] = pipe
    return models


def make_folds(X, y, folds=10, seed=42):
    """The single definition of the CV splits. The BERT script calls this too, so every model
    is trained and tested on exactly the same folds."""
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y)


def evaluate_model(name, model, X, y, folds=10, seed=42, classes=None) -> dict:
    """Stratified k-fold CV. Returns summary metrics, per-class report, confusion matrix and
    out-of-fold predictions (useful later for error analysis)."""
    classes = list(classes) if classes is not None else sorted(set(y))
    y_pred = np.empty(len(y), dtype=object)
    fold_f1 = []
    for train_idx, test_idx in make_folds(X, y, folds, seed):
        m = clone(model).fit(X[train_idx], y[train_idx])
        pred = m.predict(X[test_idx])
        y_pred[test_idx] = pred
        fold_f1.append(f1_score(y[test_idx], pred, average="macro", zero_division=0))
    return summarize(name, y, y_pred, fold_f1, classes)


def summarize(name, y, y_pred, fold_f1, classes) -> dict:
    """Shared scoring used by BOTH the baselines and the BERT script, so numbers are comparable."""
    p, r, f, _ = precision_recall_fscore_support(
        y, y_pred, labels=classes, average="macro", zero_division=0
    )
    summary = {
        "model": name,
        "accuracy": accuracy_score(y, y_pred),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f,
        "weighted_f1": f1_score(y, y_pred, labels=classes, average="weighted", zero_division=0),
        "fold_macro_f1_mean": float(np.mean(fold_f1)),
        "fold_macro_f1_std": float(np.std(fold_f1)),
    }
    report = pd.DataFrame(
        classification_report(y, y_pred, labels=classes, output_dict=True, zero_division=0)
    ).T
    cm = confusion_matrix(y, y_pred, labels=classes)
    return {"summary": summary, "report": report, "cm": cm, "y_pred": y_pred}


def plot_confusion(cm, classes, title, path) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    size = max(4.5, 0.6 * len(classes) + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Row-normalised")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_all(texts, labels, folds=10, tune=False, seed=42, out_dir=None, tag="", verbose=True):
    """Evaluate all baselines. If out_dir is given, saves CSVs and confusion-matrix PNGs."""
    X = np.asarray(texts, dtype=object)
    y = np.asarray(labels, dtype=object)
    classes = sorted(set(y))

    min_count = pd.Series(y).value_counts().min()
    if min_count < folds:
        print(f"[warn] smallest class has {min_count} samples (< {folds} folds); "
              "use --min-count or fewer folds")

    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    summaries, per_class = [], {}
    for name, model in make_models(tune=tune, seed=seed).items():
        if verbose:
            print(f"[run] {name} ({'tuned' if tune else 'default'}, {folds}-fold) ...")
        res = evaluate_model(name, model, X, y, folds=folds, seed=seed, classes=classes)
        summaries.append(res["summary"])
        per_class[name] = res["report"].loc[classes, "f1-score"]
        if out:
            res["report"].round(4).to_csv(out / f"{tag}{name}_report.csv")
            pd.DataFrame({"text": X, "true": y, "pred": res["y_pred"]}).to_csv(
                out / f"{tag}{name}_predictions.csv", index=False)
            plot_confusion(res["cm"], classes, f"{name} ({tag.strip('_') or 'cv'})",
                           out / f"{tag}{name}_confusion.png")

    summary = pd.DataFrame(summaries).set_index("model").round(4)
    per_class_df = pd.DataFrame(per_class).round(4)
    if out:
        summary.to_csv(out / f"{tag}summary.csv")
        per_class_df.to_csv(out / f"{tag}per_class_f1.csv")
    return summary, per_class_df
