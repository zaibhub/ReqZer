import pandas as pd

sheet = pd.read_csv("results_heldout/ambiguity_annotation_sheet.csv")
mine = pd.read_csv("results_heldout/label_me.csv")
sheet = sheet.drop(columns="human_ambiguous").merge(mine[["id", "human_ambiguous"]], on="id")
sheet.to_csv("results_heldout/ambiguity_annotation_sheet.csv", index=False)
print("labelled rows:", sheet["human_ambiguous"].notna().sum(), "of", len(sheet))