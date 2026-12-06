# israel-palestine-narrative-evolution

Capstone project, Applied Data Science, Mississippi State University (Chris Lightsey): how the narratives within the online discourse around the Israel-Palestine conflict evolve.

This repository contains the code, tables, and figures behind the capstone paper. The project studies how Pro-Israel and Pro-Palestine discourse on Reddit changed during the first year of the 2023 Israel-Palestine conflict, and whether a stance classifier trained on manually labeled comments carries over to comments from a later period. The version reported in the paper is the release **v1.0-capstone**.

## Research questions

1. How do the active narratives or phrases within each stance change over time?
2. Where do the two stances' narratives converge or diverge?
3. How accurately can a classifier trained on manually labeled data predict stance for comments outside its original time window?
4. Do topic patterns derived from classifier-labeled data align with those found in the manually labeled data?

## Main results

| Question | Result |
|---|---|
| Stance classification, original test split (n = 1,496) | Macro-F1: TF-IDF + logistic regression 0.646, BiLSTM 0.578, DistilBERT 0.707 (95% interval 0.686-0.728). Neural models are means of five seeds. |
| RQ1, RQ2 (topics per stance, nine periods) | Fifteen topics per side with BERTopic; each side's themes changed over the period and the two sides' topic mixes differed in every period beyond chance. |
| RQ3, outside the original window | On 177 hand-labeled extension comments, DistilBERT accuracy 0.429 (95% interval 0.360-0.496), against 0.719 on the original test split. |
| RQ4, classifier-labeled against manually labeled topics | Partly answered: the existing topics were applied to the hand-labeled sample, which is too small for a full comparison. |

## Data

Data files are **not** redistributed here; they can be downloaded from their sources.

| Source | What it is | Where to get it |
|---|---|---|
| Labeled comments (Ali et al. [7]) | 9,969 manually labeled Reddit comments in train, validation, and test files, with stance labels Pro-Israel, Pro-Palestine, Neutral | https://github.com/jami78/Conflict-Bias-Eval (downloaded September 2, 2026) |
| Raw metadata for the labeled comments | Subreddit, score, post title, and related fields for the same comments | Same repository, file `complete_data_wo_stance_label.csv` in `data/` |
| Public Reddit comment collection (Asaniczka [11]) | Continuously updated comments on the conflict; this project uses the window Aug 4 to Nov 3, 2024 | Kaggle dataset, doi: 10.34740/KAGGLE/DSV/9832871, https://www.kaggle.com/datasets/asaniczka/reddit-on-israel-palestine-daily-updated (downloaded September 9, 2026) |

Place the files in a `data/` folder: `train_data.csv`, `test_data.csv`, `val_data.csv`, `complete_data_wo_stance_label.csv` and the Kaggle file `reddit_opinion_PSE_ISR.csv`. In each notebook, set `REPO_DIR` (first cells) to the folder that contains `data/` and `models/`, and run the notebooks from the folder that holds the `.py` modules; results and figures are written to `results/` and `figures/` there. Notes on the data (details in the paper, Sections III-IV):

- The labeled files pair each comment with the wrong timestamp, so the project replaces the labeled timestamps with those recovered from the raw file by matching on comment text.
- The released splits were made at the comment level, so comments from the same thread appear in more than one split. Cross-validation grouped by post is reported as a check.
- After cleaning and de-duplication, the extension pool has 398,276 comments.
- Comments in the extension pool are not filtered by stance keywords, and many are not about the conflict (28% of the hand-labeled sample).

### Hand-labeled extension sample

For RQ3, 300 comments were drawn at random from the extension pool (100 per month, August to October 2024) and labeled by hand as Pro-Israel, Pro-Palestine, Neutral, Off-topic or Unclear, using the class definitions of [7]. The sheet contains comment text and is **not** included in this repository (`results/private/`). The sampling code and its seed are included, so the draw can be repeated from the Kaggle data. The numbers derived from the sample are in `results/extension_verified_sample.csv`, `results/extension_confusion_matrix.csv`, `results/extension_topic_assignment.csv` and `results/extension_topic_pilot_summary.csv`.

## Environment

- Python 3.9.13, Windows 10, one NVIDIA RTX 2070 (8 GB). The neural models run on a GPU; the baseline and the topic analysis also run on CPU, more slowly.
- Package versions are pinned in `requirements.txt` and `constraints.txt` (numpy 1.26.4, pandas 2.3.3, scipy 1.12.0, scikit-learn 1.2.2, transformers 4.26.1, torch 2.5.1 with CUDA 12.1, umap-learn 0.5.7, hdbscan 0.8.40, BERTopic 0.16.4).

Install in this order:

```
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt -c constraints.txt
pip install --no-deps bertopic==0.16.4
```

BERTopic is installed with `--no-deps` so that its dependencies do not change the pinned packages; sentence-transformers is not needed, because embeddings are computed with `transformers` directly. The embedding model (`sentence-transformers/all-MiniLM-L6-v2`) and DistilBERT (`distilbert-base-uncased`) are downloaded from Hugging Face on first use.

## How to reproduce the results

Run in this order:

| Step | File | What it does |
|---|---|---|
| 1 | `Data_wrangling.ipynb` | Loads and matches the labeled and raw files, cleaning, extension pool, data-quality checks, descriptive statistics, tests, exploratory figures |
| 2 | `Main_Code.ipynb` | Baseline, BiLSTM and DistilBERT: tuning, five seeds, cross-validation, single test-split evaluation, bootstrap comparison, error and robustness analysis, result tables |
| 3 | `topic_modeling.ipynb` (cells up to the one that reads the label sheet) | BERTopic per stance, time periods, divergence, stability, figures |
| 4 | `Evaluation.ipynb` | Draws the 300-comment extension sample and label sheet; after hand labeling, scores the five DistilBERT models and breaks results down by subreddit |
| 5 | `topic_modeling.ipynb` (from the cell that reads the label sheet) | Applies the existing topics to the hand-labeled sample |

`preprocessing.py`, `eda.py` and `figures.py` are modules imported by the notebooks; keep them in the same folder. Label the sheet with exactly: Pro-Israel, Pro-Palestine, Neutral, Off-Topic, Unclear.

The test split was scored once, after all settings were fixed; the notebooks stop with an error if the test split is scored a second time.

### Baseline

TF-IDF features (scikit-learn defaults) with multinomial logistic regression (L-BFGS solver, L2 penalty, balanced class weights). The grid is C in {0.1, 1, 10, 100}, n-gram range (unigrams, or unigrams and bigrams), and minimum document frequency in {2, 5}, selected by macro-F1 on the validation split. The baseline is deterministic; seeds 1-5 are used for the neural models and 42 for the topic models.

### Topic modeling

Embeddings from all-MiniLM-L6-v2, UMAP (15 neighbors, 5 components), HDBSCAN (minimum cluster size 80 for Pro-Israel and 50 for Pro-Palestine), BERTopic with c-TF-IDF; nine time periods formed by merging adjacent months so that each side has at least 100 comments in every period. Settings are fixed in the first cells of `topic_modeling.ipynb`.

## Outputs in `results/` and `figures/`

| Files | Written by | Contents |
|---|---|---|
| `baseline_*.csv`, `baseline_settings.json`, `bilstm_settings.json`, `distilbert_settings.json`, `*_tuning.csv`, `*_history.csv` | `Main_Code.ipynb` | Tuning grids, chosen settings and training histories |
| `model_comparison.csv`, `seed_validation_runs.csv`, `seed_test_runs.csv`, `cross_validation_results.csv`, `pairwise_differences.csv` | `Main_Code.ipynb` | Test results with intervals, per-seed results, grouped cross-validation and pairwise differences |
| `test_predictions.csv`, `confusion_matrices_test.csv`, `error_analysis.csv`, `robustness_results.csv` | `Main_Code.ipynb` | Test predictions, confusion matrices, error and robustness analysis |
| `Table_VIII_Test_Results.xlsx`, `Table_IX_Cost_Comparison.xlsx`, `Table_X_Robustness.xlsx` | `Main_Code.ipynb` | Tables as used in the paper |
| `topics_*.csv`, `topic_assignments_*.csv`, `topic_model_summary.csv`, `topic_by_period_*.csv`, `topic_time_tests.csv` | `topic_modeling.ipynb` | Topic tables, topic of each comment (by ID), mix by period |
| `topic_divergence_by_period.csv`, `topic_divergence_null.csv`, `topic_stability.csv`, `topic_sensitivity_forced_assignment.csv`, `pro_palestine_collapse_check.csv` | `topic_modeling.ipynb` | Divergence, shuffled-label comparison, stability and sensitivity checks |
| `extension_verified_sample.csv` | `Evaluation.ipynb` | Scores on the hand-labeled extension sample (no comment text) |
| `extension_topic_assignment.csv`, `extension_topic_pilot_summary.csv` | `topic_modeling.ipynb` | Existing topics applied to the extension sample |

Figures (`figures/`, PNG and PDF) are written by `Data_wrangling.ipynb` (exploratory figures) and `topic_modeling.ipynb` (topic figures, including `topic_story`). Files that contain comment text (`results/private/`, `results/error_examples_distilbert.csv`, `topic_examples_*.csv` in `results/private/`) and trained models and embeddings are not committed.

## Limitations

- The labeled data cover one conflict, one platform, and September 2023 to August 2024; the test split has 1,496 comments.
- Comments from the same thread appear in more than one split of the released data.
- Outside the original window, the classifier was checked only on 177 comments labeled by one annotator, and the extension pool differs in kind from the labeled data (not filtered by stance keywords, many off-topic comments).
- In the topic analysis, 38.5% of comments are unassigned, and the Pro-Palestine model is less stable across seeds than the Pro-Israel one.
- RQ4 is only partly answered.

## Ethics

All data are publicly available Reddit comments. No private information is collected, and Reddit usernames and account-level metadata are not used in the analysis. Raw comment text is not redistributed here.

## Citation

See `CITATION.cff`. The paper reference is: C. Lightsey, "Israel-Palestine narrative evolution: code and results," GitHub repository, release v1.0-capstone, 2026. https://github.com/Chris-Lightsey/israel-palestine-narrative-evolution

## References

- H. J. Ali, A. Abrar, S. M. H. Hossain, and M. F. Mridha, "Social media polarization during conflict: Insights from an ideological stance dataset on Israel-Palestine Reddit comments," arXiv:2502.00414, 2025.
- Asaniczka, "Daily public opinion on Israel-Palestine war," Kaggle, 2024, doi: 10.34740/KAGGLE/DSV/9832871.

## License

MIT
