"""Fine-tune DistilBERT / BERT on PROMISE NFR with the SAME data and folds as the baselines.

Designed for a free Kaggle/Colab GPU (also runs on CPU, just slowly).

Examples
--------
# quick smoke test (1 fold, 1 epoch) - run this first
python finetune_bert.py --data data/promise_nfr.csv --task binary --max-folds 1 --epochs 1

# full runs
python finetune_bert.py --data data/promise_nfr.csv --task binary
python finetune_bert.py --data data/promise_nfr.csv --task type
python finetune_bert.py --data data/promise_nfr.csv --task nfr
python finetune_bert.py --data data/promise_nfr.csv --task type --model bert-base-uncased

# final model for the app (trains on ALL data, saves to models/distilbert_type/)
python finetune_bert.py --data data/promise_nfr.csv --task type --final
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from src.baselines import make_folds, plot_confusion, summarize
from src.data import class_distribution, load_promise, make_task


def _fit(tok, tr_texts, tr_ids, args, n_classes, device):
    """Fine-tune a fresh model on the given texts. Fixed number of epochs, no early stopping."""
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=n_classes).to(device)

    def collate(batch):
        texts, ys = zip(*batch)
        enc = dict(tok(list(texts), padding=True, truncation=True,
                       max_length=args.max_len, return_tensors="pt"))
        enc["labels"] = torch.tensor(ys)
        return enc

    train_dl = DataLoader(list(zip(tr_texts, tr_ids)), batch_size=args.batch, shuffle=True, collate_fn=collate)

    weights = None
    if not args.no_class_weights:
        counts = np.bincount(tr_ids, minlength=n_classes).astype(float)
        weights = torch.tensor(len(tr_ids) / (n_classes * np.maximum(counts, 1)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    model.train()
    for _ in range(args.epochs):
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
    del opt, sched
    return model


def train_and_predict(tok, tr_texts, tr_ids, te_texts, args, n_classes, device):
    """Train on one CV training fold and return predicted label ids for the test fold.
    The test fold is never used for early stopping or model selection (fixed number of epochs)."""
    model = _fit(tok, tr_texts, tr_ids, args, n_classes, device)

    def collate(batch):
        texts, _ = zip(*batch)
        return dict(tok(list(texts), padding=True, truncation=True,
                        max_length=args.max_len, return_tensors="pt"))

    test_dl = DataLoader(list(zip(te_texts, [0] * len(te_texts))), batch_size=64, shuffle=False, collate_fn=collate)
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in test_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            preds.extend(model(**batch).logits.argmax(-1).cpu().tolist())

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return preds


def train_final(tok, X, y_ids, classes, args, device) -> Path:
    """Train on ALL the data and save model + tokenizer + label list for the app (src/pipeline.py).
    There is no held-out data here, so judge quality from the cross-validation results instead."""
    set_seed(args.seed)
    model = _fit(tok, list(X), y_ids, args, len(classes), device)
    name = ("distilbert" if "distil" in args.model.lower() else "bert") + f"_{args.task}"
    out_dir = Path(args.models_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "labels.json").write_text(json.dumps({"task": args.task, "classes": classes}, indent=1))
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", choices=["binary", "type", "nfr"], default="binary")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--min-count", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--final", action="store_true",
                    help="train on ALL data and save the model for the app (skips cross-validation)")
    ap.add_argument("--models-dir", default="models", help="where --final saves the model")
    ap.add_argument("--max-folds", type=int, default=None, help="only run the first N folds (smoke test)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bert] device: {device} | model: {args.model}")
    if device.type == "cpu":
        print("[bert] WARNING: no GPU found - this will be slow. On Kaggle enable GPU in Settings > Accelerator.")

    df = load_promise(args.data, args.text_col, args.label_col)
    task_df, label_col = make_task(df, args.task, args.min_count)
    print(f"\nTask: {args.task}  |  {len(task_df)} requirements")
    print(class_distribution(task_df, label_col).to_string(), "\n")

    X = task_df["text"].to_numpy(dtype=object)
    y = task_df[label_col].to_numpy(dtype=object)
    classes = sorted(set(y))
    cid = {c: i for i, c in enumerate(classes)}
    y_ids = np.array([cid[v] for v in y])

    tok = AutoTokenizer.from_pretrained(args.model)

    if args.final:
        out_dir = train_final(tok, X, y_ids, classes, args, device)
        print(f"[bert] final model trained on all {len(X)} requirements and saved to {out_dir}/")
        return

    y_pred = np.empty(len(y), dtype=object)
    done = np.zeros(len(y), dtype=bool)
    fold_f1 = []
    t0 = time.time()

    for fold, (tr, te) in enumerate(make_folds(X, y, args.folds, args.seed)):
        if args.max_folds is not None and fold >= args.max_folds:
            break
        set_seed(args.seed + fold)
        ids = train_and_predict(tok, list(X[tr]), y_ids[tr], list(X[te]), args, len(classes), device)
        pred = np.array([classes[i] for i in ids], dtype=object)
        y_pred[te] = pred
        done[te] = True
        fold_f1.append(f1_score(y[te], pred, average="macro", zero_division=0))
        print(f"[bert] fold {fold + 1}/{args.folds}  macro-F1 = {fold_f1[-1]:.4f}  ({time.time() - t0:.0f}s elapsed)")

    if not done.all():
        print(f"[bert] PARTIAL RUN: scoring only the {done.sum()} requirements in the folds that ran")
    short = args.model.split("/")[-1].replace("-base", "").replace("-uncased", "").replace("-cased", "")
    res = summarize(short, y[done], y_pred[done], fold_f1, classes)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.task}_{short}_" + ("partial_" if not done.all() else "")
    summary = pd.DataFrame([res["summary"]]).set_index("model").round(4)
    per_class = res["report"].loc[classes, ["f1-score"]].rename(columns={"f1-score": short}).round(4)
    summary.to_csv(out / f"{tag}summary.csv")
    per_class.to_csv(out / f"{tag}per_class_f1.csv")
    res["report"].round(4).to_csv(out / f"{tag}report.csv")
    pd.DataFrame({"text": X[done], "true": y[done], "pred": y_pred[done]}).to_csv(
        out / f"{tag}predictions.csv", index=False)
    plot_confusion(res["cm"], classes, f"{short} ({args.task})", out / f"{tag}confusion.png")

    pd.set_option("display.width", 160)
    print("\n=== Summary (pooled out-of-fold predictions) ===")
    print(summary.to_string())
    print("\n=== Per-class F1 ===")
    print(per_class.to_string())
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
