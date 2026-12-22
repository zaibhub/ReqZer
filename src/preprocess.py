"""Optional text preprocessing for the baselines: stop-word removal and lemmatization (spaCy)."""
_NLP = None


def _nlp():
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _NLP


def preprocess_texts(texts, mode="none"):
    """mode: none | stop | lemma | both. Stateless, so applying it before cross-validation leaks nothing."""
    texts = [str(t) for t in texts]
    if mode == "none":
        return texts
    out = []
    for doc in _nlp().pipe(texts, batch_size=64):
        toks = []
        for t in doc:
            if t.is_space or t.is_punct:
                continue
            if mode in ("stop", "both") and t.is_stop:
                continue
            toks.append((t.lemma_ if mode in ("lemma", "both") else t.text).lower())
        out.append(" ".join(toks))
    return out