"""Checks for the ambiguity detector and the actor/action extractor.

Run from the project root:   python tests/test_ambiguity.py

Part 1: lexicon rules (no dependencies).
Part 2: extraction logic on hand-built dependency parses (no spaCy needed).
Part 3: real spaCy parses, only if spaCy + en_core_web_sm are installed. Parser output can vary a
        little between model versions, so mismatches here are printed as WARN, not failures.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ambiguity import analyze_requirement, find_flags  # noqa: E402
from src.extraction import analyze_structure  # noqa: E402


def cats(text):
    return {(f.category, f.term.lower()) for f in find_flags(text)}


# ---------------------------------------------------------------- Part 1: lexicon
def test_lexicon():
    assert ("vague_term", "user-friendly") in cats("The interface shall be user-friendly.")
    assert ("vague_term", "user friendly") in cats("The interface shall be user friendly.")
    assert ("open_ended", "etc.") in cats("It shall support PDF, DOC, etc.")
    assert ("open_ended", "and/or") in cats("Email and/or SMS shall be used.")
    assert ("loophole", "if possible") in cats("Backups shall run nightly if possible.")
    assert ("loophole", "as appropriate") in cats("Staff shall be notified as appropriate.")
    assert ("weak_modal", "should") in cats("The system should log errors.")
    assert ("unquantified", "several") in cats("The system shall support several languages.")
    # longest phrase wins: "as soon as possible" must not also yield "possible"-type fragments
    got = cats("Respond as soon as possible.")
    assert ("vague_term", "as soon as possible") in got and len(got) == 1, got
    # measurable comparatives are NOT flagged, vague ones are
    assert not any(c == "comparative" for c, _ in cats("Response shall take more than 5 seconds."))
    assert ("comparative", "faster") in cats("The new system shall be faster.")
    assert not any(c == "comparative" for c, _ in cats("It shall be more than twice as accurate."))
    # "faster and more reliable" is a comparison, not an "and more" (= etc.) list ending
    got = cats("The new version shall be faster and more reliable.")
    assert ("comparative", "more") in got and not any(c == "open_ended" for c, _ in got), got
    # clean requirement -> no flags
    clean = "The system shall respond to search queries within 2 seconds."
    assert find_flags(clean) == [], find_flags(clean)
    # whole-word matching: 'format' must not trigger 'or', 'timelines' must not trigger 'timely'
    assert find_flags("The report format shall list project timelines.") == []
    r = analyze_requirement("The UI shall be fast and user-friendly, etc.")
    assert r["is_ambiguous"] and r["n_flags"] == 3 and r["ambiguity_score"] == 9, r
    r = analyze_requirement(clean)
    assert not r["is_ambiguous"] and r["ambiguity_score"] == 0
    r = analyze_requirement("The product shall be easy to use. 95% of users must find the product easy to use.")
    assert not r["is_ambiguous"], r                       # vague word + measurable quantity
    r = analyze_requirement("Only authorized personnel can access the records.")
    assert not r["is_ambiguous"] and "weak_modal:can" in r["flags"], r   # weak modal alone is a hint
    assert analyze_requirement("The system shall be available at all times.")["is_ambiguous"]
    assert analyze_requirement("The product shall be free of computer viruses.")["is_ambiguous"]
    assert analyze_requirement("The system shall have a professional appearance.")["is_ambiguous"]
    assert not analyze_requirement("The system shall operate within the Windows XP Professional operating system.")["is_ambiguous"]
    assert ("open_ended", "but not be limited to") in cats("It shall include (but not be limited to) classes and rooms.")
    print("part 1 (lexicon): OK")


# ---------------------------------------------------------------- Part 2: fake parses
class Tok:
    def __init__(self, i, text, lemma, pos, dep, head):
        self.i, self.text, self.lemma_, self.pos_, self.dep_, self.head_i = i, text, lemma, pos, dep, head
        self.lower_ = text.lower()
        self.children = []


class Chunk:
    def __init__(self, root, text, start, end):
        self.root, self.text, self.start, self.end = root, text, start, end


class Span:
    def __init__(self, root):
        self.root = root


class Doc:
    def __init__(self, spec, chunk_spec):
        self.toks = [Tok(i, *row) for i, row in enumerate(spec)]
        for t in self.toks:
            if t.head_i != t.i:
                self.toks[t.head_i].children.append(t)
        self.noun_chunks = [
            Chunk(self.toks[r], " ".join(t.text for t in self.toks[a:b]), a, b) for r, a, b in chunk_spec
        ]
        root = next(t for t in self.toks if t.dep_ == "ROOT")
        self.sents = [Span(root)]

    def __iter__(self):
        return iter(self.toks)


def test_extraction():
    # "The system shall allow the user to export reports."
    d = Doc([("The", "the", "DET", "det", 1), ("system", "system", "NOUN", "nsubj", 3),
             ("shall", "shall", "AUX", "aux", 3), ("allow", "allow", "VERB", "ROOT", 3),
             ("the", "the", "DET", "det", 5), ("user", "user", "NOUN", "dobj", 3),
             ("to", "to", "PART", "aux", 7), ("export", "export", "VERB", "xcomp", 3),
             ("reports", "report", "NOUN", "dobj", 7), (".", ".", "PUNCT", "punct", 3)],
            [(1, 0, 2), (5, 4, 6), (8, 8, 9)])
    s = analyze_structure(d)
    assert (s["subject"], s["actor"], s["action"], s["object"]) == ("system", "user", "export", "reports"), s
    assert not s["passive"] and not s["no_subject"]

    # Same sentence, ALTERNATIVE parse: "export" is a ccomp with its own subject "user"
    d = Doc([("The", "the", "DET", "det", 1), ("system", "system", "NOUN", "nsubj", 3),
             ("shall", "shall", "AUX", "aux", 3), ("allow", "allow", "VERB", "ROOT", 3),
             ("the", "the", "DET", "det", 5), ("user", "user", "NOUN", "nsubj", 7),
             ("to", "to", "PART", "aux", 7), ("export", "export", "VERB", "ccomp", 3),
             ("reports", "report", "NOUN", "dobj", 7), (".", ".", "PUNCT", "punct", 3)],
            [(1, 0, 2), (5, 4, 6), (8, 8, 9)])
    s = analyze_structure(d)
    assert (s["subject"], s["actor"], s["action"], s["object"]) == ("system", "user", "export", "reports"), s

    # REAL parse produced by en_core_web_sm for the same sentence: the model mis-tags "export" as a
    # NOUN, reads "to export reports" as a prepositional phrase, and gives no verb relation at all.
    d = Doc([("The", "the", "DET", "det", 1), ("system", "system", "NOUN", "nsubj", 3),
             ("shall", "shall", "AUX", "aux", 3), ("allow", "allow", "VERB", "ROOT", 3),
             ("the", "the", "DET", "det", 5), ("user", "user", "NOUN", "dobj", 3),
             ("to", "to", "ADP", "prep", 5), ("export", "export", "NOUN", "compound", 8),
             ("reports", "report", "NOUN", "pobj", 6), (".", ".", "PUNCT", "punct", 3)],
            [(1, 0, 2), (5, 4, 6), (8, 7, 9)])
    s = analyze_structure(d)
    assert (s["subject"], s["actor"], s["action"], s["object"]) == ("system", "user", "export", "reports"), s

    # Fallback must NOT fire when 'to' does not directly follow the beneficiary
    # "The system shall allow the user access to the reports."
    d = Doc([("The", "the", "DET", "det", 1), ("system", "system", "NOUN", "nsubj", 3),
             ("shall", "shall", "AUX", "aux", 3), ("allow", "allow", "VERB", "ROOT", 3),
             ("the", "the", "DET", "det", 5), ("user", "user", "NOUN", "dobj", 3),
             ("access", "access", "NOUN", "dobj", 3), ("to", "to", "ADP", "prep", 6),
             ("the", "the", "DET", "det", 9), ("reports", "report", "NOUN", "pobj", 7),
             (".", ".", "PUNCT", "punct", 3)],
            [(1, 0, 2), (5, 4, 6), (6, 6, 7), (9, 8, 10)])
    s = analyze_structure(d)
    assert s["action"] == "allow" and s["actor"] == "system", s

    # Subject attached to a nested clause, not to the root: must NOT be reported as "no subject"
    # "Lists that are displayed must be coded."  (root = coded; subject hangs off 'displayed')
    d = Doc([("Lists", "list", "NOUN", "nsubjpass", 3), ("that", "that", "PRON", "nsubjpass", 3),
             ("are", "be", "AUX", "auxpass", 3), ("displayed", "display", "VERB", "relcl", 6),
             ("must", "must", "AUX", "aux", 6), ("be", "be", "AUX", "auxpass", 6),
             ("coded", "code", "VERB", "ROOT", 6), (".", ".", "PUNCT", "punct", 6)], [(0, 0, 1)])
    # make the subject hang off the relative clause only (root has no direct subject child)
    d.toks[0].dep_, d.toks[0].head_i = "nsubjpass", 3
    d.toks[6].children[:] = [t for t in d.toks[6].children if t.i != 0]
    d.toks[3].children.append(d.toks[0])
    s = analyze_structure(d)
    assert not s["no_subject"], s

    # "Passwords shall be encrypted."  (agentless passive)
    d = Doc([("Passwords", "password", "NOUN", "nsubjpass", 3), ("shall", "shall", "AUX", "aux", 3),
             ("be", "be", "AUX", "auxpass", 3), ("encrypted", "encrypt", "VERB", "ROOT", 3),
             (".", ".", "PUNCT", "punct", 3)], [(0, 0, 1)])
    s = analyze_structure(d)
    assert s["passive"] and s["agentless_passive"] and s["actor"] is None, s
    assert (s["action"], s["object"]) == ("encrypt", "Passwords"), s

    # "Reports shall be generated by the system."  (passive WITH agent)
    d = Doc([("Reports", "report", "NOUN", "nsubjpass", 3), ("shall", "shall", "AUX", "aux", 3),
             ("be", "be", "AUX", "auxpass", 3), ("generated", "generate", "VERB", "ROOT", 3),
             ("by", "by", "ADP", "agent", 3), ("the", "the", "DET", "det", 6),
             ("system", "system", "NOUN", "pobj", 4), (".", ".", "PUNCT", "punct", 3)],
            [(0, 0, 1), (6, 5, 7)])
    s = analyze_structure(d)
    assert s["passive"] and not s["agentless_passive"] and s["actor"] == "system", s

    # "The system shall be able to export reports."
    d = Doc([("The", "the", "DET", "det", 1), ("system", "system", "NOUN", "nsubj", 3),
             ("shall", "shall", "AUX", "aux", 3), ("be", "be", "AUX", "ROOT", 3),
             ("able", "able", "ADJ", "acomp", 3), ("to", "to", "PART", "aux", 6),
             ("export", "export", "VERB", "xcomp", 4), ("reports", "report", "NOUN", "dobj", 6),
             (".", ".", "PUNCT", "punct", 3)], [(1, 0, 2), (7, 7, 8)])
    s = analyze_structure(d)
    assert (s["actor"], s["action"], s["object"]) == ("system", "export", "reports"), s

    # "The system shall be available."  (copular)
    d = Doc([("The", "the", "DET", "det", 1), ("system", "system", "NOUN", "nsubj", 3),
             ("shall", "shall", "AUX", "aux", 3), ("be", "be", "AUX", "ROOT", 3),
             ("available", "available", "ADJ", "acomp", 3), (".", ".", "PUNCT", "punct", 3)],
            [(1, 0, 2)])
    s = analyze_structure(d)
    assert (s["actor"], s["action"]) == ("system", "be available"), s

    # "Response time under 2 seconds."  (fragment: no subject, no action)
    d = Doc([("Response", "response", "NOUN", "compound", 1), ("time", "time", "NOUN", "ROOT", 1),
             ("under", "under", "ADP", "prep", 1), ("2", "2", "NUM", "nummod", 4),
             ("seconds", "second", "NOUN", "pobj", 2), (".", ".", "PUNCT", "punct", 1)], [(1, 0, 2)])
    s = analyze_structure(d)
    assert s["no_subject"] and s["action"] is None, s

    # pronoun detection and flag assembly through analyze_requirement
    d = Doc([("The", "the", "DET", "det", 1), ("system", "system", "NOUN", "nsubj", 3),
             ("shall", "shall", "AUX", "aux", 3), ("notify", "notify", "VERB", "ROOT", 3),
             ("it", "it", "PRON", "dobj", 3), (".", ".", "PUNCT", "punct", 3)], [(1, 0, 2)])
    r = analyze_requirement("The system shall notify it.", d)
    assert "pronoun:it" in r["flags"], r
    d2 = Doc([("Passwords", "password", "NOUN", "nsubjpass", 3), ("shall", "shall", "AUX", "aux", 3),
              ("be", "be", "AUX", "auxpass", 3), ("encrypted", "encrypt", "VERB", "ROOT", 3),
              (".", ".", "PUNCT", "punct", 3)], [(0, 0, 1)])
    r = analyze_requirement("Passwords shall be encrypted.", d2)
    assert "passive_no_agent" in r["flags"] and not r["is_ambiguous"] and r["ambiguity_score"] == 1, r
    print("part 2 (extraction on hand-built parses): OK")


# ---------------------------------------------------------------- Part 3: real spaCy
def test_real_spacy():
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
    except Exception as e:  # not installed here: skip quietly
        print(f"part 3 (real spaCy): skipped ({type(e).__name__})")
        return
    cases = [
        ("The system shall allow the user to export reports.", {"passive": False, "actor": "user", "action": "export"}),
        ("Passwords shall be encrypted.", {"passive": True, "agentless_passive": True}),
        ("Reports shall be generated by the system.", {"passive": True, "agentless_passive": False, "actor": "system"}),
        ("The system shall be able to export reports.", {"action": "export"}),
        ("Response time under 2 seconds.", {"no_subject": True}),
    ]
    warns = 0
    for text, expect in cases:
        s = analyze_structure(nlp(text))
        for k, v in expect.items():
            got = s[k]
            if isinstance(got, str) and isinstance(v, str):
                ok = got.lower() == v.lower()
            else:
                ok = got == v
            if not ok:
                warns += 1
                print(f"  WARN  {text!r}: {k} expected {v!r}, got {got!r}")
    print(f"part 3 (real spaCy): done, {warns} warning(s)")


if __name__ == "__main__":
    test_lexicon()
    test_extraction()
    test_real_spacy()
    print("\nAll checks passed.")
