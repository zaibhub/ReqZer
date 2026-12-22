"""Ambiguity detection + actor/action extraction.

Examples
--------
# try it on one sentence
python run_ambiguity.py text "The system shall be fast and user-friendly, etc."

# analyse a whole dataset (PROMISE csv/arff, or a .txt file with one requirement per line)
python run_ambiguity.py analyze --data data/promise_nfr.csv

# evaluation, step 1: export a random sample for you to label by hand
python run_ambiguity.py sample --data data/promise_nfr.csv --n 100
#   open results/ambiguity_annotation_sheet.csv and fill column human_ambiguous with 1 or 0
# evaluation, step 2: score the detector against your labels
python run_ambiguity.py score --sheet results/ambiguity_annotation_sheet.csv

Add --no-spacy to skip the linguistic layer (word-list checks only).
"""
import argparse
from pathlib import Path

import pandas as pd

from src.ambiguity import analyze_requirement, analyze_requirements, load_nlp
from src.data import load_promise


def read_requirements(path: str) -> pd.DataFrame:
    if Path(path).suffix.lower() == ".txt":
        lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()]
        return pd.DataFrame({"text": [ln for ln in lines if ln]})
    return load_promise(path)


def get_nlp(args):
    return None if args.no_spacy else load_nlp()


def cmd_text(args) -> None:
    nlp = get_nlp(args)
    doc = nlp(args.sentence) if nlp is not None else None
    r = analyze_requirement(args.sentence, doc)
    for k in ["is_ambiguous", "ambiguity_score", "flags", "passive", "agentless_passive",
              "subject", "actor", "action", "object"]:
        print(f"{k:18}: {r[k]}")


def cmd_parse(args) -> None:
    """Print the real dependency parse so extraction problems can be diagnosed."""
    nlp = load_nlp()
    doc = nlp(args.sentence)
    print(f"{'i':>2}  {'token':<14}{'lemma':<14}{'pos':<7}{'dep':<10}head")
    for t in doc:
        print(f"{t.i:>2}  {t.text:<14}{t.lemma_:<14}{t.pos_:<7}{t.dep_:<10}{t.head.text} ({t.head.i})")
    from src.extraction import analyze_structure

    print("\n", analyze_structure(doc))


def cmd_analyze(args) -> None:
    df = read_requirements(args.data)
    res = analyze_requirements(df["text"], get_nlp(args))
    for extra in ("label_type", "label_binary", "code"):
        if extra in df.columns:
            res[extra] = df[extra].values
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "ambiguity_analysis.csv", index=False)

    n = len(res)
    print(f"\n{n} requirements analysed | ambiguous: {int(res['is_ambiguous'].sum())} "
          f"({res['is_ambiguous'].mean():.1%})")
    cats = res["flags"].str.split("; ").explode()
    cats = cats[cats.notna() & (cats != "")].str.split(":").str[0]
    print("\nFlags by category (a requirement can have several):")
    print(cats.value_counts().to_string())
    terms = res["flags"].str.split("; ").explode()
    terms = terms[terms.notna() & (terms != "")]
    print("\nMost frequent flagged terms:")
    print(terms.value_counts().head(20).to_string())
    if "label_type" in res.columns:
        print("\nShare of ambiguous requirements by class:")
        print(res.groupby("label_type")["is_ambiguous"].mean().round(3).sort_values(ascending=False).to_string())
    print("\nTop 10 by ambiguity score:")
    top = res.sort_values("ambiguity_score", ascending=False).head(10)
    for _, r in top.iterrows():
        print(f"  [{r['ambiguity_score']}] {r['text'][:110]}  ->  {r['flags']}")
    print(f"\nSaved results/ambiguity_analysis.csv")


def cmd_sample(args) -> None:
    df = read_requirements(args.data)
    res = analyze_requirements(df["text"], get_nlp(args))
    sheet = res[["text", "flags", "is_ambiguous"]].rename(columns={"flags": "auto_flags", "is_ambiguous": "auto_ambiguous"})
    sheet["auto_ambiguous"] = sheet["auto_ambiguous"].astype(int)
    sheet = sheet.sample(n=min(args.n, len(sheet)), random_state=args.seed).reset_index(drop=True)
    sheet.insert(0, "id", range(1, len(sheet) + 1))
    sheet["human_ambiguous"] = ""
    sheet["notes"] = ""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ambiguity_annotation_sheet.csv"
    sheet.to_csv(path, index=False)
    print(f"Wrote {len(sheet)} randomly sampled requirements to {path}")
    print("Fill column human_ambiguous: 1 = this requirement really is vague/ambiguous, 0 = it is clear.")
    print("Judge the requirement itself first; look at auto_flags only afterwards to avoid being biased.")


def cmd_score(args) -> None:
    sheet = pd.read_csv(args.sheet)
    sheet["human_ambiguous"] = pd.to_numeric(sheet["human_ambiguous"], errors="coerce")
    labelled = sheet.dropna(subset=["human_ambiguous"])
    if labelled.empty:
        raise SystemExit("No labels found: fill the human_ambiguous column with 1 or 0 first.")
    y, p = labelled["human_ambiguous"].astype(int), labelled["auto_ambiguous"].astype(int)
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else float("nan")
    print(f"Labelled: {len(labelled)} of {len(sheet)} rows | human says ambiguous: {int(y.sum())}")
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}  Accuracy={(tp + tn) / len(labelled):.3f}")
    if fp:
        print("\nFalse alarms (flagged but you said clear) - candidates to remove from the lexicon:")
        for _, r in labelled[(p == 1) & (y == 0)].iterrows():
            print(f"  {r['auto_flags']}  <-  {str(r['text'])[:100]}")
    if fn:
        print("\nMisses (you said ambiguous but nothing was flagged) - candidates to add:")
        for _, r in labelled[(p == 0) & (y == 1)].iterrows():
            print(f"  {str(r['text'])[:110]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("text", help="analyse one sentence")
    t.add_argument("sentence")
    t.add_argument("--no-spacy", action="store_true")
    t.set_defaults(fn=cmd_text)

    pa = sub.add_parser("parse", help="show the spaCy dependency parse of one sentence (debugging)")
    pa.add_argument("sentence")
    pa.set_defaults(fn=cmd_parse)

    a = sub.add_parser("analyze", help="analyse a dataset")
    a.add_argument("--data", required=True)
    a.add_argument("--out", default="results")
    a.add_argument("--no-spacy", action="store_true")
    a.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("sample", help="export a random sample to label by hand")
    s.add_argument("--data", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", default="results")
    s.add_argument("--no-spacy", action="store_true")
    s.set_defaults(fn=cmd_sample)

    c = sub.add_parser("score", help="score the detector against your labels")
    c.add_argument("--sheet", required=True)
    c.set_defaults(fn=cmd_score)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
