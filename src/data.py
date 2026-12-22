"""Data loading and cleaning for the PROMISE NFR dataset.

Supports the original PROMISE ARFF file and the expanded PROMISE_exp CSV.
Column names are auto-detected; override with text_col / label_col if needed.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

# PROMISE NFR class codes -> readable names
CODE_TO_NAME = {
    "F": "Functional",
    "A": "Availability",
    "FT": "Fault Tolerance",
    "L": "Legal",
    "LF": "Look and Feel",
    "MN": "Maintainability",
    "O": "Operational",
    "PE": "Performance",
    "PO": "Portability",
    "SC": "Scalability",
    "SE": "Security",
    "US": "Usability",
}


def _key(s) -> str:
    """Lowercase letters only, so 'Look & Feel', 'look-and-feel' and 'LF' compare cleanly."""
    return re.sub(r"[^a-z]", "", str(s).lower())


_ALIASES: dict[str, str] = {}
for _code, _name in CODE_TO_NAME.items():
    _ALIASES[_key(_code)] = _code
    _ALIASES[_key(_name)] = _code
_ALIASES["lookfeel"] = "LF"  # "Look & Feel" -> "lookfeel"


def clean_text(s) -> str:
    """Light cleaning only: keep case and punctuation (BERT and spaCy both use them)."""
    s = str(s).replace(" ", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip('"').strip()


def _read_arff(path: Path) -> pd.DataFrame:
    """Minimal ARFF reader (scipy cannot parse string attributes, which PROMISE uses)."""
    names: list[str] = []
    data_lines: list[str] = []
    in_data = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if in_data:
                data_lines.append(s)
            elif s.lower().startswith("@attribute"):
                m = re.match(r"@attribute\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))", s, re.I)
                names.append(m.group(1) or m.group(2) or m.group(3))
            elif s.lower().startswith("@data"):
                in_data = True
    rows = list(csv.reader(data_lines, quotechar="'", escapechar="\\", skipinitialspace=True))
    good = [r for r in rows if len(r) == len(names)]
    if len(good) != len(rows):
        print(f"[data] warning: skipped {len(rows) - len(good)} malformed ARFF rows")
    return pd.DataFrame(good, columns=names)


def _read_raw(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".arff":
        return _read_arff(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    # Detect the delimiter from the header line (PROMISE CSVs are often ';'-separated)
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        header = fh.readline()
    sep = max([",", ";", "\t", "|"], key=header.count)
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig", encoding_errors="replace")


def _detect_text_col(df: pd.DataFrame) -> str:
    for c in df.columns:
        lc = str(c).lower()
        if "requirement" in lc and "text" in lc:
            return c
    for c in df.columns:
        if str(c).lower() in {"text", "requirement", "requirements", "sentence"}:
            return c
    candidates = [
        c for c in df.columns
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])
    ]
    if not candidates:
        raise ValueError("Could not find a text column; pass text_col=...")
    return max(candidates, key=lambda c: df[c].astype(str).str.len().mean())


def _detect_label_col(df: pd.DataFrame) -> str:
    lower = {str(c).lower(): c for c in df.columns}
    for p in ("class", "label", "type", "category", "nfr"):
        if p in lower:
            return lower[p]
    for c in df.columns:
        lc = str(c).lower()
        if "class" in lc and not lc.startswith("is"):
            return c
    raise ValueError(f"Could not find a label column in {list(df.columns)}; pass label_col=...")


def load_promise(
    path,
    text_col: str | None = None,
    label_col: str | None = None,
    dedupe: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load PROMISE NFR and return a tidy DataFrame.

    Columns returned:
        text, raw_text, code, label_type, label_binary, is_functional (+ project_id if present)
    """
    raw = _read_raw(Path(path))
    text_col = text_col or _detect_text_col(raw)
    label_col = label_col or _detect_label_col(raw)
    if verbose:
        print(f"[data] {len(raw)} rows | text column: {text_col!r} | label column: {label_col!r}")

    df = pd.DataFrame(
        {"raw_text": raw[text_col].astype(str), "raw_label": raw[label_col].astype(str)}
    )
    if "ProjectID" in raw.columns:
        df["project_id"] = raw["ProjectID"]
    df["text"] = df["raw_text"].map(clean_text)
    df["code"] = df["raw_label"].map(lambda v: _ALIASES.get(_key(v)))

    bad = df[df["code"].isna()]
    if len(bad) and verbose:
        print(f"[data] dropping {len(bad)} rows with unrecognised labels, e.g. "
              f"{sorted(bad['raw_label'].unique())[:10]}")
    df = df[df["code"].notna() & (df["text"].str.len() > 0)].copy()
    if df.empty:
        raise ValueError(
            f"No usable rows after cleaning. Text column={text_col!r}, label column={label_col!r}. "
            f"Label values found: {sorted(raw[label_col].astype(str).unique())[:15]}. "
            "Pass --text-col / --label-col, or tell me these values so the label map can be extended."
        )

    if dedupe:
        before = len(df)
        df = df.drop_duplicates(subset="text").copy()
        if verbose and len(df) != before:
            print(f"[data] removed {before - len(df)} duplicate requirement texts (avoids train/test leakage)")

    df["is_functional"] = df["code"].eq("F")
    df["label_binary"] = df["is_functional"].map({True: "Functional", False: "Non-functional"})
    df["label_type"] = df["code"].map(CODE_TO_NAME)
    return df.reset_index(drop=True)


def class_distribution(df: pd.DataFrame, col: str) -> pd.DataFrame:
    counts = df[col].value_counts()
    out = pd.DataFrame({"count": counts, "percent": (counts / counts.sum() * 100).round(1)})
    out.index.name = col
    return out


def drop_rare(df: pd.DataFrame, col: str, min_count: int = 10, verbose: bool = True) -> pd.DataFrame:
    """Drop classes with fewer than min_count samples (needed for stratified k-fold)."""
    counts = df[col].value_counts()
    rare = counts[counts < min_count]
    if len(rare) and verbose:
        print(f"[data] dropping classes with < {min_count} samples: {rare.to_dict()}")
    return df[~df[col].isin(rare.index)].copy()


def make_task(df: pd.DataFrame, task: str, min_count: int = 10, verbose: bool = True):
    """Return (dataframe, label_column) for one of the three classification tasks.

    binary : Functional vs Non-functional
    type   : Functional + every NFR subtype (multi-class)
    nfr    : NFR subtypes only (functional requirements removed)
    """
    if task == "binary":
        out, col = df, "label_binary"
    elif task == "type":
        out, col = df, "label_type"
    elif task == "nfr":
        out, col = df[~df["is_functional"]], "label_type"
    else:
        raise ValueError("task must be 'binary', 'type' or 'nfr'")
    out = drop_rare(out, col, min_count, verbose)
    return out.reset_index(drop=True), col
