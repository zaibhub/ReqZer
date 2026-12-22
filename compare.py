"""Merge baseline and BERT results for one task into a single table + chart.

Run after both run_baselines.py and finetune_bert.py have written to results/.

python compare.py --task type
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "type", "nfr"], required=True)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    res = Path(args.results)

    summaries = [pd.read_csv(f, index_col=0) for f in sorted(res.glob(f"{args.task}_*summary.csv"))
                 if "comparison" not in f.name and "partial" not in f.name]
    per_class = [pd.read_csv(f, index_col=0) for f in sorted(res.glob(f"{args.task}_*per_class_f1.csv"))
                 if "comparison" not in f.name and "partial" not in f.name]
    if not summaries:
        raise SystemExit(f"No result files found in {res}/ for task '{args.task}'")

    summary = pd.concat(summaries)
    per_class_df = pd.concat(per_class, axis=1)
    cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
            "fold_macro_f1_mean", "fold_macro_f1_std"]
    summary = summary[cols].sort_values("macro_f1", ascending=False)

    summary.to_csv(res / f"{args.task}_comparison_summary.csv")
    per_class_df.to_csv(res / f"{args.task}_comparison_per_class_f1.csv")
    pd.set_option("display.width", 180)
    print(f"=== {args.task}: all models, sorted by macro-F1 ===")
    print(summary.to_string())
    print("\n=== Per-class F1 ===")
    print(per_class_df.to_string())

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.barh(summary.index[::-1], summary["macro_f1"][::-1], color="#4C78A8")
    for i, v in enumerate(summary["macro_f1"][::-1]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 (10-fold CV)")
    ax.set_title(f"Model comparison: {args.task}")
    fig.tight_layout()
    fig.savefig(res / f"{args.task}_comparison_macro_f1.png", dpi=150)
    print(f"\nSaved comparison files to {res}/")


if __name__ == "__main__":
    main()
