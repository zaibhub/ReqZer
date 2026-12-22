"""Ambiguity detection for requirement statements.

Two layers:
1. Lexicon layer (this file, no dependencies): vague terms, loopholes, open-ended phrases,
   unquantified words, comparatives, superlatives, weak modals.
2. Linguistic layer (src/extraction.py, needs a spaCy model): agentless passives, missing subject,
   ambiguous pronouns, plus actor/action extraction.

The categories follow the idea of "requirements smells" (e.g. Femmer et al.); check that reference
before citing it in your report. Edit LEXICON freely: the annotation workflow in run_ambiguity.py
tells you which entries cause false alarms.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

# severity weight per category (3 = strong smell, 1 = weak hint)
SEVERITY = {
    "vague_term": 3,
    "loophole": 3,
    "open_ended": 3,
    "unquantified": 2,
    "comparative": 2,
    "superlative": 2,
    "absolute": 2,
    "weak_modal": 1,
    "passive_no_agent": 1,
    "pronoun": 1,
    "no_subject": 1,
}
AMBIGUOUS_MIN_SEVERITY = 2  # a requirement counts as "ambiguous" if any flag has severity >= this

LEXICON: dict[str, list[str]] = {
    "vague_term": [
        "fast", "quick", "quickly", "slow", "easy", "easily", "easy to use", "simple", "simply",
        "user-friendly", "friendly", "intuitive", "flexible", "robust", "efficient", "efficiently",
        "effective", "effectively", "reliable", "adequate", "adequately", "appropriate",
        "appropriately", "sufficient", "sufficiently", "reasonable", "reasonably", "acceptable",
        "suitable", "normal", "normally", "typical", "typically", "usual", "usually", "good",
        "great", "nice", "modern", "seamless", "seamlessly", "smooth", "smoothly", "minimal",
        "significant", "significantly", "soon", "promptly", "timely", "periodically",
        "frequently", "regularly", "occasionally", "shortly", "as soon as possible", "asap",
        "state of the art", "user friendly",
        "professional appearance", "professional look", "professional manner",
        "professional design", "conservative", "cater to", "attractive", "appealing", "clear", "fun", "bright",
        "vibrant", "consistent", "properly", "high availability", "high performance", "high quality",
    ],
    "loophole": [
        "as appropriate", "as needed", "as necessary", "as required", "as applicable",
        "if possible", "where possible", "when possible", "wherever possible", "whenever possible",
        "if necessary", "when necessary", "if required", "if needed", "when needed",
        "if applicable", "where applicable", "when applicable", "if appropriate",
        "when appropriate", "where appropriate", "if feasible", "where feasible",
        "where practical", "as far as possible", "as much as possible",
        "to the extent possible", "to the extent practical", "at the discretion of",
    ],
    "open_ended": [
        "etc", "etc.", "and so on", "and so forth", "and/or", "including but not limited to",
        "but not limited to", "but not be limited to", "not be limited to", "such as", "e.g.", "for example", "among others",
        "and others", "or similar", "or equivalent", "examples include", "for instance",
    ],
    "absolute": [
        "at all times", "always", "never", "100%", "completely", "without problems",
        "error-free", "error free", "free of", "any and all", "any browser", "any html browser",
        "any web browser", "any computer", "any work computer", "any device", "any platform",
        "any operating system",
    ],
    "unquantified": [
        "some", "several", "many", "few", "a few", "various", "multiple", "numerous",
        "a number of", "a lot of", "lots of", "a variety of", "a range of", "most",
    ],
    "comparative": [
        "better", "worse", "higher", "lower", "greater", "larger", "smaller", "faster",
        "slower", "quicker", "easier", "simpler", "more", "less", "fewer", "improved",
    ],
    "superlative": [
        "best", "worst", "fastest", "highest", "lowest", "greatest", "largest", "smallest",
        "easiest", "simplest", "optimal", "optimum", "ideal",
    ],
    "weak_modal": ["may", "might", "could", "should", "can"],
    # Used only when no spaCy model is available (spaCy mode finds real pronouns by POS tag instead)
    "pronoun": ["it", "they", "them"],
}

# Extra regex appended after a category's phrases. A comparative followed by "than <quantity>"
# is measurable ("more than 90%", "more than twice as fast"), so it is not flagged.
_QUANTITY = r"(?:\d|twice|thrice|double|triple|half|one|two|three|four|five|ten|hundred|thousand)"
_SUFFIX = {"comparative": rf"(?!\s+than\s+{_QUANTITY})"}


def _compile(category: str, phrases: list[str]) -> re.Pattern:
    parts = []
    for p in sorted(set(phrases), key=len, reverse=True):
        words = [w for w in re.split(r"[\s\-]+", p.strip()) if w]
        parts.append(r"[\s\-]+".join(re.escape(w) for w in words))
    body = "|".join(parts)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w){_SUFFIX.get(category, '')}", re.IGNORECASE)


# A vague word is not reported when the requirement also states a measurable quantity
# ("easy to use ... 95% of users"), because the quantity is what makes it testable.
_QUANTITY_RE = re.compile(
    r"\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|fifty|hundred|thousand|twice|half)\b",
    re.IGNORECASE,
)

_PATTERNS = {cat: _compile(cat, phrases) for cat, phrases in LEXICON.items()}


@dataclass
class Flag:
    category: str
    term: str
    start: int
    end: int

    @property
    def severity(self) -> int:
        return SEVERITY[self.category]

    def __str__(self) -> str:
        return f"{self.category}:{self.term.lower()}"


def find_flags(text: str, include_pronouns: bool = True) -> list[Flag]:
    """Return lexicon flags. When phrases overlap, the longest one wins."""
    cands: list[Flag] = []
    for cat, rx in _PATTERNS.items():
        if cat == "pronoun" and not include_pronouns:
            continue
        for m in rx.finditer(text):
            cands.append(Flag(cat, m.group(0), m.start(), m.end()))
    cands.sort(key=lambda f: (-(f.end - f.start), f.start))
    kept: list[Flag] = []
    for f in cands:
        if all(f.end <= k.start or f.start >= k.end for k in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: f.start)


def analyze_requirement(text: str, doc=None) -> dict:
    """Analyse one requirement. Pass a spaCy `doc` to add the linguistic checks and extraction."""
    flags = find_flags(text, include_pronouns=doc is None)
    if _QUANTITY_RE.search(text):
        flags = [f for f in flags if f.category != "vague_term"]
    row = {
        "passive": None, "agentless_passive": None,
        "subject": None, "actor": None, "action": None, "object": None,
    }
    if doc is not None:
        from .extraction import analyze_structure

        s = analyze_structure(doc)
        for pr in s["pronouns"]:
            flags.append(Flag("pronoun", pr, -1, -1))
        if s["agentless_passive"]:
            flags.append(Flag("passive_no_agent", "agentless passive", -1, -1))
        if s["no_subject"]:
            flags.append(Flag("no_subject", "no subject", -1, -1))
        row.update({k: s[k] for k in row})

    score = sum(f.severity for f in flags)
    row.update(
        {
            "text": text,
            "n_flags": len(flags),
            "ambiguity_score": score,
            "is_ambiguous": any(f.severity >= AMBIGUOUS_MIN_SEVERITY for f in flags),
            "flags": "; ".join(str(f) for f in flags),
        }
    )
    return row


def analyze_requirements(texts, nlp=None, batch_size: int = 64) -> pd.DataFrame:
    """Analyse many requirements. `nlp` is an optional loaded spaCy pipeline."""
    texts = [str(t) for t in texts]
    if nlp is None:
        rows = [analyze_requirement(t) for t in texts]
    else:
        rows = [analyze_requirement(t, d) for t, d in zip(texts, nlp.pipe(texts, batch_size=batch_size))]
    cols = ["text", "is_ambiguous", "ambiguity_score", "n_flags", "flags",
            "passive", "agentless_passive", "subject", "actor", "action", "object"]
    return pd.DataFrame(rows)[cols]


def load_nlp(model: str = "en_core_web_sm"):
    """Load the spaCy pipeline with a helpful message if it is missing."""
    try:
        import spacy

        return spacy.load(model)
    except ImportError as e:
        raise SystemExit("spaCy is not installed: pip install spacy") from e
    except OSError as e:
        raise SystemExit(f"spaCy model missing: python -m spacy download {model}") from e
