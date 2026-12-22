<!-- ReqZer -->

# AI-Powered Software Requirements Analyzer

**Live demo:** https://reqzer.streamlit.app/

NLP semester project (COMSATS University Islamabad). Given a software requirements specification (SRS), the tool classifies each requirement (Functional or an NFR subtype), flags ambiguity, and extracts the actor and action.

## Features
- **Classification** into Functional and NFR subtypes (Availability, Fault Tolerance, Legal, Look and Feel,
  Maintainability, Operational, Performance, Scalability, Security, Usability), using TF-IDF baselines and a
  fine-tuned DistilBERT.
- **Ambiguity detection**: word lists (vague terms, loopholes, open-ended phrases, unquantified words,
  comparatives, superlatives, weak modals, absolutes) plus spaCy rules (agentless passive, missing subject, pronouns).
- **Actor / action / object extraction** from the spaCy dependency parse.
- **One pipeline and a Streamlit demo** that combine all three on a pasted or uploaded SRS.

## Setup
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Data
Use `promise_nfr.csv` from github.com/tobhey/NoRBERT (`Code/Task1_to_3_original_Promise_NFR_dataset/`), a
semicolon-separated file, and put it in `data/`. It has 625 rows; 3 duplicate texts are removed. Classes with fewer
than `--min-count` (default 10) samples are dropped, which removes Portability (1 sample) and leaves 11 classes.
`data/sample_requirements.csv` is a tiny **synthetic** file for testing the code only; scores on it mean nothing.
`data/sample_srs.txt` and `data/long_srs.txt` (if present) are example SRS inputs for the demo.

## Tasks
| Task | Classes |
|---|---|
| `binary` | Functional vs Non-functional |
| `type` | Functional + 10 NFR subtypes (11 classes) |
| `nfr` | NFR subtypes only (10 classes) |

## Run the baselines
```bash
python run_baselines.py --data data/promise_nfr.csv --task binary
python run_baselines.py --data data/promise_nfr.csv --task type
python run_baselines.py --data data/promise_nfr.csv --task nfr
python run_baselines.py --data data/promise_nfr.csv --task type --tune          # nested grid search (slower)
python run_baselines.py --data data/promise_nfr.csv --task type --preprocess lemma --out results_pp_lemma
```
`--preprocess` is one of `none | stop | lemma | both` (spaCy lemmatization / stop-word removal).
Outputs go to `results/` (or `--out`): summary table, per-class F1, per-model reports, confusion matrices and
out-of-fold predictions (used for error analysis).

Notes
- TF-IDF (1-2 grams) is fitted inside each training fold only, so there is no leakage.
- Models: Logistic Regression, Linear SVM, Multinomial NB, Complement NB (class-balanced where supported).
- Metrics are computed on pooled out-of-fold predictions; mean and std of per-fold macro-F1 are also reported.

## Fine-tune DistilBERT (GPU recommended; Kaggle notebook provided)
```bash
python finetune_bert.py --data data/promise_nfr.csv --task binary --max-folds 1 --epochs 1   # smoke test
python finetune_bert.py --data data/promise_nfr.csv --task type
python compare.py --task type        # merges baseline + BERT results into one table and chart
```
BERT uses exactly the same cleaned data and the same CV folds as the baselines (both call `make_folds`), a fixed
number of epochs (5, lr 5e-5, batch 16, max length 128; no tuning on the test fold), and class-weighted loss.
Scoring is shared (`summarize`). `kaggle_bert.ipynb` runs all of this step by step on a free Kaggle GPU.

## Final models and the combined pipeline
```bash
python train_final.py --data data/promise_nfr.csv                         # SVM on all data -> models/svm_type.joblib
python finetune_bert.py --data data/promise_nfr.csv --task type --final   # on Kaggle -> models/distilbert_type/
python -m src.pipeline --file data/sample_srs.txt                         # classify + ambiguity + actor/action
python -m src.pipeline --file data/sample_srs.txt --classifier bert --out report.csv
```
`RequirementAnalyzer` (`src/pipeline.py`) splits pasted SRS text into requirements (bullets, numbering, ids such as
`REQ-12:` are stripped; headings are skipped), predicts the type, and adds ambiguity flags and actor/action.
If spaCy is missing it falls back to word-list checks. Final models are trained on ALL data, so quote the
cross-validation results, not the final model, as their accuracy. Portability is not predicted. The DistilBERT
model (about 250 MB) is not stored in the repository.

## Demo app
```bash
streamlit run app.py
```
Paste or upload an SRS, then choose TF-IDF + LinearSVM (default) or DistilBERT (needs `models/distilbert_type/`).
The app shows summary counts, charts, a per-requirement table and a CSV download.

## Ambiguity detection and extraction tools
```bash
python tests/test_ambiguity.py                                           # self-checks (part 3 uses real spaCy)
python run_ambiguity.py text "The system shall be fast and user-friendly, etc."
python run_ambiguity.py parse "The system shall allow the user to export reports."   # show the dependency parse
python run_ambiguity.py analyze --data data/promise_nfr.csv              # category counts, top terms
python run_ambiguity.py sample --data data/promise_nfr.csv --n 100       # export a random sample to label by hand
python run_ambiguity.py score --sheet results/ambiguity_annotation_sheet.csv   # precision / recall / F1 vs labels
```

## Results (10-fold stratified CV, macro-F1)
| Task | LinearSVM | DistilBERT |
|---|---|---|
| binary | 0.930 | 0.923 |
| type (11 classes) | 0.714 | 0.731 |
| nfr (10 classes) | 0.740 | 0.711 |

- Differences are within fold-to-fold noise (std about 0.08): the models are comparable.
- Tuning helped Naive Bayes variants but not the SVM. Lemmatization gave about +0.02 for the linear models;
  stop-word removal did not help. Baselines were tuned and DistilBERT was run with default settings.
- Hardest classes for every model: Fault Tolerance and Maintainability (few examples, overlapping wording).
- Ambiguity detector, 82 unseen rows: precision 0.88, recall 0.37, F1 0.52. The labels were drafted with AI
  assistance and reviewed by the author. It is precise but misses semantic ambiguity.
- Actor / action / object extraction, 30 unseen requirements judged by hand: 93% / 93% / 90% (lenient),
  80% / 90% / 73% (strict, exact spans).

## Layout
```
app.py             Streamlit demo
src/data.py        loading, label mapping, task construction
src/baselines.py   models, cross-validation, metrics, plots
src/preprocess.py  optional spaCy lemmatization / stop-word removal for the baselines
src/ambiguity.py   word-list ambiguity detector, scoring, DataFrame output
src/extraction.py  spaCy passive / missing-actor checks and actor / action / object extraction
src/pipeline.py    combined RequirementAnalyzer (classify + ambiguity + actor/action)
run_baselines.py   baselines entry point
run_ambiguity.py   ambiguity detection, annotation sheet, scoring
train_final.py     final SVM trained on all data for the app
finetune_bert.py   DistilBERT/BERT cross-validated fine-tuning and final training
compare.py         merge all results for one task
kaggle_bert.ipynb  step-by-step Kaggle notebook
tests/             synthetic sample-data generator, ambiguity / extraction checks
make_label_sheet.py  builds the hand-labelling sheet for the held-out ambiguity evaluation
merge_labels.py      merges hand labels back into the sheet before scoring
```

## Limitations
- Trained on PROMISE NFR (625 requirements, older student projects): modern wording can be misclassified,
  and rare classes (Fault Tolerance, Maintainability, Legal) are weak. Some PROMISE labels are arguable.
- Ambiguity detection is rule-based with low recall on semantic ambiguity.
- Extraction is rule-based on spaCy parses and can cut spans short (coordinated objects) or fail on
  sentences that start with a subordinate clause.
