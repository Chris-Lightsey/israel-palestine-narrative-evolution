# israel-palestine-narrative-evolution
Capstone project for the creation of a tool exploring how the narratives within the online discourse around the Israel-Palestine Conflict evolve

This repository contains the code, tables, and figures behind the capstone paper. The project studies how Pro-Israel and Pro-Palestine discourse on Reddit changed during the first year of the 2023 Israel-Palestine conflict, and whether a stance classifier trained on manually labeled comments carries over to comments from a later period.

## Research questions

1. How do the active narratives or phrases within each stance change over time?
2. Where do the two stances' narratives converge or diverge?
3. How accurately can a classifier trained on manually labeled data predict stance for comments outside its original time window?
4. Do topic patterns derived from classifier-labeled data align with those found in the manually labeled data?

## Project status

| Stage | Paper section | Status |
|---|---|---|
| Introduction | I | Complete
| Data acquisition and preparation | II-III | Complete |
| Exploratory analysis and statistics | IV | Complete |
| Visualization and interpretation | V | Complete |
| Baseline model (TF-IDF + logistic regression) | VI | Complete (validation results only) |


The test split has not been used for any fitting, tuning, or model selection, and no test-split result has been looked at yet.

## Data

Data files are **not** redistributed here, they can be downloaded from their respective sources.

| Source | What it is | Where to get it |
|---|---|---|
| Labeled comments (Ali et al. [7]) | 9,969 manually labeled Reddit comments in train, validation, and test files, with stance labels Pro-Israel, Pro-Palestine, Neutral | https://github.com/jami78/Conflict-Bias-Eval (downloaded September 2, 2026) |
| Raw metadata for the labeled comments | Subreddit, score, post title, and related fields for the same comments | Same repository from file `complete_data_wo_stance_label.csv` in `data/` |
| Public Reddit comment collection (Asaniczka [11]) | Continuously updated comments on the conflict; this project uses the window Aug 4 to Nov 3, 2024 | Kaggle dataset, doi: 10.34740/KAGGLE/DSV/9832871 https://www.kaggle.com/datasets/asaniczka/reddit-on-israel-palestine-daily-updated (downloaded September 9, 2026) |

Notes on the data (details in the paper, Sections III-IV):

- The labeled files pair each comment with the wrong timestamp, so the project replaces the labeled timestamps with those recovered from the raw file by matching on comment text.
- The released splits were made at the comment level, so comments from the same thread appear in more than one split.
- After cleaning and de-duplication, the extension pool has 398,276 comments.

## Environment
- Python 3.9.13
- Main packages: pandas, numpy, scipy, matplotlib, scikit-learn **1.2.2**

### Baseline

TF-IDF features (scikit-learn defaults) with multinomial logistic regression (L-BFGS solver, L2 penalty, balanced class weights). The grid is C in {0.1, 1, 10, 100}, n-gram range (unigrams, or unigrams and bigrams), and minimum document frequency in {2, 5}, selected by macro-F1 on the validation split. The test split is not used.

Outputs written to `results/`:

| File | Contents |
|---|---|
| `baseline_tuning.csv` | Validation scores for all 16 settings |
| `baseline_validation_metrics.csv` | Metrics for the selected setting |
| `baseline_confusion_matrix.csv` | Validation confusion matrix |
| `baseline_top_terms.csv` | Highest-weight terms per class |
| `baseline_settings.json` | Settings, versions, and split sizes |

## Ethics

All data are publicly available Reddit comments. No private information is collected, and Reddit usernames and account-level metadata are not used in the analysis.

## References

- H. J. Ali, A. Abrar, S. M. H. Hossain, and M. F. Mridha, "Social media polarization during conflict: Insights from an ideological stance dataset on Israel-Palestine Reddit comments," arXiv:2502.00414, 2025.
- Asaniczka, "Daily public opinion on Israel-Palestine war," Kaggle, 2024, doi: 10.34740/KAGGLE/DSV/9832871.

