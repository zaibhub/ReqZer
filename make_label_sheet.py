import pandas as pd

s = pd.read_csv("results_heldout/ambiguity_annotation_sheet.csv")
s[["id", "text", "human_ambiguous"]].to_csv(
    "results_heldout/label_me.csv", index=False, encoding="utf-8-sig"
)
print("wrote results_heldout/label_me.csv with", len(s), "rows")