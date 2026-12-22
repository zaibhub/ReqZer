"""Run the TF-IDF baselines on PROMISE NFR.

Examples
--------
python run_baselines.py --data data/PROMISE_exp.csv --task binary
python run_baselines.py --data data/PROMISE_exp.csv --task type --tune
python run_baselines.py --data data/PROMISE_exp.csv --task nfr
"""
import argparse

import pandas as pd

from src.baselines import run_all
from src.data import class_distribution, load_promise, make_task
from src.preprocess import preprocess_texts

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="PROMISE NFR file (.csv / .arff / .xlsx)")
    ap.add_argument("--task", choices=["binary", "type", "nfr"], default="binary")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--min-count", type=int, default=10, help="drop classes with fewer samples")
    ap.add_argument("--tune", action="store_true", help="grid search inside each fold (slower)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--keep-duplicates", action="store_true")
    ap.add_argument("--preprocess", choices=["none", "stop", "lemma", "both"], default="none",
                    help="stop-word removal and/or lemmatization before TF-IDF (ablation)")
    args = ap.parse_args()

    df = load_promise(args.data, args.text_col, args.label_col, dedupe=not args.keep_duplicates)
    task_df, label_col = make_task(df, args.task, args.min_count)

    print(f"\nTask: {args.task}  |  {len(task_df)} requirements")
    print(class_distribution(task_df, label_col).to_string(), "\n")

    texts = preprocess_texts(task_df["text"], args.preprocess)
    summary, per_class = run_all(
        texts, task_df[label_col], folds=args.folds, tune=args.tune,
        seed=args.seed, out_dir=args.out, tag=f"{args.task}_",
    )
   
    pd.set_option("display.width", 160)
    print("\n=== Summary (pooled out-of-fold predictions) ===")
    print(summary.to_string())
    print("\n=== Per-class F1 ===")
    print(per_class.to_string())
    print(f"\nSaved results to {args.out}/")


if __name__ == "__main__":
    main()
