"""Train the FINAL TF-IDF + Linear SVM classifier on ALL the data and save it for the app.

python train_final.py --data data/promise_nfr.csv
python train_final.py --data data/promise_nfr.csv --tune     # grid search first (slower)

Saves models/svm_type.joblib (+ svm_type_meta.json). The model predicts Functional plus the NFR
subtypes. It is trained on every requirement, so there is no held-out score here: use the
cross-validation results from run_baselines.py to describe its accuracy.
"""
import argparse
import json
from pathlib import Path

import joblib

from src.baselines import make_models
from src.data import class_distribution, load_promise, make_task


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--min-count", type=int, default=10, help="drop classes with fewer samples (as in the experiments)")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models-dir", default="models")
    args = ap.parse_args()

    df = load_promise(args.data)
    task_df, col = make_task(df, "type", args.min_count)
    print(class_distribution(task_df, col).to_string(), "\n")

    X = task_df["text"].to_numpy(dtype=object)
    y = task_df[col].to_numpy(dtype=object)
    model = make_models(tune=args.tune, seed=args.seed)["LinearSVM"].fit(X, y)

    out = Path(args.models_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "svm_type.joblib")
    meta = {
        "task": "type",
        "model": "TF-IDF (1-2 grams) + LinearSVC, class_weight=balanced" + (", grid-searched" if args.tune else ""),
        "classes": sorted(set(y)),
        "n_train": int(len(y)),
        "min_count": args.min_count,
    }
    (out / "svm_type_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"Saved {out / 'svm_type.joblib'}  ({len(y)} training requirements, {len(meta['classes'])} classes)")


if __name__ == "__main__":
    main()
