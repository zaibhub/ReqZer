"""Generate a SMALL SYNTHETIC sample (same columns as PROMISE_exp) for testing the code.

These sentences are template-generated and trivially separable, so scores on them mean
nothing. They exist only to check that the pipeline runs end to end without the real data.
"""
import itertools
from pathlib import Path

import pandas as pd

actors = ["customer", "administrator", "student", "manager"]
fn = ["create an account", "reset a password", "export a monthly report",
      "update the profile", "search the product catalog", "view the order history"]

classes = {
    "F": [f"The system shall allow the {a} to {f}." for a, f in itertools.product(actors, fn)],
    "SE": [f"The system shall {v} all {d} to prevent unauthorized access." for v, d in itertools.product(
        ["encrypt", "protect", "authenticate access to"], ["user data", "stored passwords", "payment records", "session tokens"])],
    "PE": [f"The system shall {v} within {t} seconds under normal load." for v, t in itertools.product(
        ["load each page", "return search results", "process a transaction"], [2, 3, 5, 10])],
    "US": [f"The interface shall be easy to learn so that a new {u} can {t} within {m} minutes." for u, t, m in itertools.product(
        ["user", "clerk"], ["complete a task", "find help", "submit a form"], [10, 15])],
    "O": [f"The product shall run on {os_} and integrate with the existing {s}." for os_, s in itertools.product(
        ["Windows", "Linux", "macOS"], ["database server", "payroll system", "email service", "LDAP directory"])],
}

rows = []
for code, texts in classes.items():
    for i, t in enumerate(texts[:12]):
        rows.append({"ProjectID": i % 3 + 1, "RequirementText": t, "class": code})

out = Path(__file__).resolve().parents[1] / "data" / "sample_requirements.csv"
out.parent.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print(f"wrote {len(rows)} synthetic rows to {out}")
