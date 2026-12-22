"""Linguistic checks and actor/action extraction from a spaCy dependency parse.

Uses only: token.dep_, token.pos_, token.lemma_, token.lower_, token.text, token.i, token.children,
doc.sents (span.root) and doc.noun_chunks (chunk.root, chunk.text). That small surface is what the
hand-built-parse tests in tests/test_ambiguity.py exercise.

Dependency label names differ slightly between spaCy model families, so both spellings are accepted
(nsubjpass / nsubj:pass, dobj / obj, auxpass / aux:pass).
"""
from __future__ import annotations

PASSIVE_DEPS = {"nsubjpass", "nsubj:pass", "auxpass", "aux:pass"}
SUBJ_DEPS = {"nsubj", "nsubjpass", "nsubj:pass", "csubj", "csubjpass"}
OBJ_DEPS = {"dobj", "obj"}
AGENT_DEPS = {"agent"}
# "The system shall ALLOW the user TO export": the real doer/action sit behind these verbs
CAUSATIVE = {"allow", "enable", "let", "permit"}
AMBIG_PRONOUNS = {"it", "they", "them", "this", "these", "those"}
DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "its", "their", "each", "every"}


def _chunk_map(doc) -> dict:
    return {c.root.i: c for c in doc.noun_chunks}


def _phrase(tok, chunks) -> str:
    """Noun-chunk text for a head token, without a leading determiner."""
    c = chunks.get(tok.i)
    words = (c.text if c is not None else tok.text).split()
    while len(words) > 1 and words[0].lower() in DETERMINERS:
        words = words[1:]
    return " ".join(words)


def _child(tok, deps):
    for c in tok.children:
        if c.dep_ in deps:
            return c
    return None


def _strip_leading(text: str, word: str) -> str:
    words = text.split()
    if words and words[0].lower() == word.lower():
        words = words[1:]
    while len(words) > 1 and words[0].lower() in DETERMINERS:
        words = words[1:]
    return " ".join(words)


def _infinitive_fallback(verb, tokens, chunk_list):
    """'allow the user TO export reports' recognised by position, not by dependency label.

    The small spaCy model often mis-tags verbs that are also nouns (export, search, update, view,
    load, display ...) after 'to', so no xcomp/ccomp exists. Returns (action_token, object_text) or None.
    """
    dobj = _child(verb, OBJ_DEPS)
    if dobj is None:
        return None
    end = dobj.i + 1
    for c in chunk_list:
        if c.start <= dobj.i < c.end:
            end = c.end
            break
    if end + 1 >= len(tokens) or tokens[end].lower_ != "to":
        return None
    act = tokens[end + 1]
    if act.pos_ not in {"VERB", "NOUN", "PROPN"}:
        return None
    obj_text = None
    for c in chunk_list:
        if c.end > act.i and c.start >= act.i:  # first noun phrase that starts at/after the action word
            obj_text = _strip_leading(c.text, act.text if c.start == act.i else "") or None
            break
    return act, obj_text


def _resolve_action(root, tokens=(), chunk_list=()):
    """Follow 'allow X to <verb>' and 'be able to <verb>' chains to the real action verb.
    Returns (verb_token, beneficiary_token_or_None, object_text_or_None). The object text is only
    set by the position-based fallback; otherwise the caller reads the verb's dobj."""
    verb, beneficiary = root, None
    for _ in range(3):
        if verb.lemma_ not in CAUSATIVE and verb.lemma_ != "be":
            break
        # spaCy parses "allow the user to export" in two ways: xcomp (user = dobj of 'allow') or
        # ccomp (user = nsubj of 'export'). Accept both.
        nxt = _child(verb, {"xcomp", "ccomp"})
        if nxt is None:
            for c in verb.children:  # "be able to export": xcomp hangs off the adjective
                if c.dep_ in {"acomp", "attr"}:
                    nxt = _child(c, {"xcomp", "ccomp"})
                    if nxt is not None:
                        break
        if nxt is None:
            if verb.lemma_ in CAUSATIVE:
                fb = _infinitive_fallback(verb, tokens, chunk_list)
                if fb is not None:
                    return fb[0], _child(verb, OBJ_DEPS), fb[1]
            break
        if verb.lemma_ in CAUSATIVE and beneficiary is None:
            beneficiary = _child(verb, OBJ_DEPS) or _child(nxt, SUBJ_DEPS)
        verb = nxt
    return verb, beneficiary, None


def analyze_structure(doc) -> dict:
    """Voice, subject/actor/action/object and missing-subject information for one requirement."""
    tokens = list(doc)
    passive = any(t.dep_ in PASSIVE_DEPS for t in tokens)
    agent = next((t for t in tokens if t.dep_ in AGENT_DEPS), None)
    pronouns = [t.text for t in tokens if t.pos_ == "PRON" and t.lower_ in AMBIG_PRONOUNS]
    out = {
        "passive": passive,
        "agentless_passive": passive and agent is None,
        "subject": None, "actor": None, "action": None, "object": None,
        "no_subject": True, "pronouns": pronouns,
    }
    sents = list(doc.sents)
    if not sents:
        return out
    chunk_list = list(doc.noun_chunks)
    chunks = {c.root.i: c for c in chunk_list}
    root = sents[0].root

    # Prefer the root's own subject; fall back to any subject in the text so that a parser quirk
    # (subject attached to another clause) is not reported as a missing subject.
    subj = _child(root, SUBJ_DEPS) or next((t for t in tokens if t.dep_ in SUBJ_DEPS), None)
    out["no_subject"] = subj is None
    out["subject"] = _phrase(subj, chunks) if subj is not None else None

    if root.pos_ not in {"VERB", "AUX"}:  # fragment such as "Response time under 2 seconds."
        return out

    verb, beneficiary, fallback_obj = _resolve_action(root, tokens, chunk_list)
    action = verb.lemma_
    if verb is root and root.lemma_ == "be":  # copular: "The system shall be available."
        comp = _child(root, {"acomp", "attr"})
        if comp is not None:
            action = f"be {comp.text}"
    out["action"] = action

    # Voice of the clause that carries the action. Judging it from the whole text made any passive in a
    # subordinate clause ("ensure that users are allowed ...") flip the main clause to passive.
    clause_passive = any(c.dep_ in PASSIVE_DEPS for c in verb.children)
    if clause_passive:
        clause_agent = next((c for c in verb.children if c.dep_ in AGENT_DEPS), None) or agent
        if clause_agent is not None:
            pobj = _child(clause_agent, {"pobj", "obj"})
            out["actor"] = _phrase(pobj, chunks) if pobj is not None else None
        patient = _child(verb, {"nsubjpass", "nsubj:pass"})
        out["object"] = _phrase(patient, chunks) if patient is not None else out["subject"]
    else:
        out["actor"] = _phrase(beneficiary, chunks) if beneficiary is not None else out["subject"]
        obj = _child(verb, OBJ_DEPS)
        if fallback_obj is not None:
            out["object"] = fallback_obj
        else:
            out["object"] = _phrase(obj, chunks) if obj is not None else None
    return out
