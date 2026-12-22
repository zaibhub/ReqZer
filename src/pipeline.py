"""One pipeline: classify -> detect ambiguity -> extract actor/action, for a whole SRS.

from src.pipeline import RequirementAnalyzer
az = RequirementAnalyzer(classifier="svm")            # or "bert" (needs models/distilbert_type/)
df = az.analyze(open("srs.txt").read())               # text or a list of requirement strings
print(az.summary(df))

Command line:   python -m src.pipeline --file srs.txt [--classifier bert] [--out report.csv]
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .ambiguity import analyze_requirements

# Leading numbering / bullets / requirement ids that should not be part of the requirement text
_PREFIX = re.compile(
    r"^\s*(?:[-*•●▪]+\s*|\(?\d+(?:\.\d+)*[.)]\s+|(?:REQ|FR|NFR|SR|R)[-_ ]?\d+(?:\.\d+)*\s*[:.)-]\s*)",
    re.IGNORECASE,
)
MIN_WORDS = 4  # lines shorter than this are treated as headings, not requirements
_VERBISH = re.compile(r"\b(shall|must|should|will|can|may|is|are|be|has|have)\b", re.IGNORECASE)

def split_requirements(text: str) -> list[str]:
    """Turn pasted SRS text into a list of requirement statements.

    One requirement per non-empty line (bullets / numbering / ids such as 'REQ-12:' are stripped).
    If the whole input is one long paragraph, it is split into sentences instead.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) == 1 and len(lines[0]) > 200:
        lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", lines[0]) if s.strip()]
    out = []
    for ln in lines:
        ln = _PREFIX.sub("", ln).strip()
        if len(ln.split()) < MIN_WORDS:
            continue
        # a line with no sentence ending and no verb/modal is a heading, not a requirement
        if not ln.endswith((".", "!", "?")) and not _VERBISH.search(ln):
            continue
        out.append(ln)
    return out


class RequirementAnalyzer:
    """Loads a trained classifier plus (optionally) a spaCy model and analyses requirements."""

    def __init__(self, classifier: str = "svm", models_dir: str = "models", use_spacy: bool = True,
                 spacy_model: str = "en_core_web_sm", bert_dir: str | None = None):
        self.classifier = classifier
        self.models_dir = Path(models_dir)
        self.bert_dir = Path(bert_dir) if bert_dir else self.models_dir / "distilbert_type"
        self.nlp, self.nlp_status = None, "spaCy disabled"
        if use_spacy:
            try:
                import spacy

                self.nlp = spacy.load(spacy_model)
                self.nlp_status = f"spaCy model {spacy_model}"
            except Exception as e:  # missing package or model: fall back to word-list checks only
                self.nlp_status = (f"spaCy unavailable ({type(e).__name__}); using word-list checks only. "
                                   f"Install with: pip install spacy && python -m spacy download {spacy_model}")
        if classifier == "svm":
            self._load_svm()
        elif classifier == "bert":
            self._load_bert()
        else:
            raise ValueError("classifier must be 'svm' or 'bert'")

    # ---- classifiers -------------------------------------------------------------------
    @staticmethod
    def available_classifiers(models_dir: str = "models") -> list[str]:
        d = Path(models_dir)
        out = []
        if (d / "svm_type.joblib").exists():
            out.append("svm")
        if (d / "distilbert_type" / "labels.json").exists():
            out.append("bert")
        return out

    def _load_svm(self) -> None:
        import joblib

        path = self.models_dir / "svm_type.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train it first: python train_final.py --data data/promise_nfr.csv")
        self._svm = joblib.load(path)

    def _load_bert(self) -> None:
        if not (self.bert_dir / "labels.json").exists():
            raise FileNotFoundError(
                f"{self.bert_dir} not found. Train it on Kaggle with: "
                "python finetune_bert.py --data data/promise_nfr.csv --task type --final "
                "and copy the models/distilbert_type folder here.")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.bert_dir)
        self._bert = AutoModelForSequenceClassification.from_pretrained(self.bert_dir).eval()
        self._classes = json.loads((self.bert_dir / "labels.json").read_text())["classes"]

    def predict_types(self, texts: list[str]):
        """Return (labels, confidences). Confidence is a softmax probability for BERT, None for the SVM."""
        if not texts:
            return [], []
        if self.classifier == "svm":
            import numpy as np
            scores = self._svm.decision_function(texts)
            top2 = np.sort(scores, axis=1)[:, -2:]
            margin = top2[:, 1] - top2[:, 0]          # gap between best and second-best class
            conf = [round(float(1 / (1 + np.exp(-2 * m))), 3) for m in margin]
            return list(self._svm.predict(texts)), conf
        labels, conf = [], []
        with self._torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = self._tok(texts[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt")
                prob = self._torch.softmax(self._bert(**enc).logits, dim=-1)
                top = prob.max(dim=-1)
                labels += [self._classes[j] for j in top.indices.tolist()]
                conf += [round(float(v), 3) for v in top.values.tolist()]
        return labels, conf

    # ---- main entry point --------------------------------------------------------------
    def analyze(self, text_or_list) -> pd.DataFrame:
        texts = split_requirements(text_or_list) if isinstance(text_or_list, str) else [str(t) for t in text_or_list]
        cols = ["id", "requirement", "kind", "type", "confidence", "is_ambiguous", "ambiguity_score",
                "flags", "passive", "subject", "actor", "action", "object"]
        if not texts:
            return pd.DataFrame(columns=cols)
        types, conf = self.predict_types(texts)
        amb = analyze_requirements(texts, self.nlp)
        df = pd.DataFrame({
            "id": range(1, len(texts) + 1),
            "requirement": texts,
            "kind": ["Functional" if t == "Functional" else "Non-functional" for t in types],
            "type": types,
            "confidence": conf,
        })
        for c in ["is_ambiguous", "ambiguity_score", "flags", "passive", "subject", "actor", "action", "object"]:
            df[c] = amb[c].values
        return df[cols]

    @staticmethod
    def summary(df: pd.DataFrame) -> dict:
        n = len(df)
        flags = df["flags"].str.split("; ").explode()
        flags = flags[flags.notna() & (flags != "")]
        return {
            "requirements": n,
            "functional": int((df["kind"] == "Functional").sum()),
            "non_functional": int((df["kind"] == "Non-functional").sum()),
            "by_type": df["type"].value_counts().to_dict(),
            "ambiguous": int(df["is_ambiguous"].sum()),
            "ambiguous_pct": round(100 * float(df["is_ambiguous"].mean()), 1) if n else 0.0,
            "top_flags": flags.value_counts().head(8).to_dict(),
        }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Analyse an SRS text file.")
    ap.add_argument("--file", required=True, help="text file: one requirement per line (or one paragraph)")
    ap.add_argument("--classifier", choices=["svm", "bert"], default="svm")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--no-spacy", action="store_true")
    ap.add_argument("--out", default=None, help="optional CSV report path")
    args = ap.parse_args()

    az = RequirementAnalyzer(args.classifier, args.models_dir, use_spacy=not args.no_spacy)
    print(f"[pipeline] classifier={args.classifier} | {az.nlp_status}")
    df = az.analyze(Path(args.file).read_text(encoding="utf-8", errors="replace"))
    pd.set_option("display.width", 200, "display.max_colwidth", 70)
    print(df[["id", "requirement", "type", "is_ambiguous", "flags", "actor", "action"]].to_string(index=False))
    print("\nSummary:", json.dumps(az.summary(df), indent=1))
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
