# Credit Risk Scoring System

A reproducible educational system for analyzing credit-card payment defaults (UCI dataset 350). **Not for real credit decisions.**

**Current stage: 6, final offline scoring and reproducibility.** Data quality, SQL feature engineering, train-only EDA, baseline and model comparison, frozen test evaluation, JSON/CSV inference and model documentation.

### Measured stage 5 results

The following values are from the original completed experiment, not estimates from the stage 6 code. The final algorithm was chosen by validation ROC-AUC before test evaluation.

| Model | Validation ROC-AUC | Validation AP | Validation F1 |
|---|---:|---:|---:|
| Dummy | 0.500000 | 0.221167 | 0.362222 |
| Logistic Regression | 0.756748 | 0.516231 | 0.520893 |
| Random Forest | 0.776269 | 0.542365 | 0.540770 |
| HistGradientBoosting | 0.777227 | 0.541335 | 0.534242 |

The frozen HistGradientBoosting model achieved **test ROC-AUC 0.790371, AP 0.580091, F1 0.552334** on 6,000 held-out clients. The validation-selected threshold was approximately 0.26101717; the predictor uses the full-precision value in metadata. See [comparison](reports/comparison.md), [final test](reports/final_test.md), and the generated [model card](reports/model_card.md). These historical holdout results are not production-quality assurances.

## Current data pipeline

```text
UCI 350 -- fetch-data --> verified CSV + SHA-256 manifest
                          |
                          +--> data-quality --> reports/data_quality.md
                          |
                          +--> load-db --> PostgreSQL clients / monthly_history / targets
                                              |
                                              +--> SQL feature view (30 predictors)
                                              |             + separate target by client_id
                                              |
                                              +--> make-splits (frozen 60/20/20)
                                                        |
                                                        +--> run-eda (TRAIN only)
                                                                   |
                                                                   +--> reports/eda.md
                                                                   +--> reports/statistics.md
                                                                   +--> reports/figures/*.png
```

Source: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), ID 350; I-Cheng Yeh; [DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H); CC BY 4.0. Source observations are for April–September 2005, with the next-payment default as the label. The UCI source returns 30,000 clients, 23 input variables and a binary target. `data/raw/uci_350_original.csv` is a local UTF-8 CSV export of the official `ucimlrepo.data.original`, **not** the original XLS file bytes. The manifest records UCI source metadata, SHA-256 and acquisition time. Values are not automatically imputed, recoded or dropped.

## Requirements and reproducibility

Python 3.12, `uv`, PostgreSQL 16 in Docker Desktop (Linux containers / WSL2), Windows CMD. Python libraries include Pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn, SQLAlchemy and psycopg. Project dependencies are controlled by `pyproject.toml` and the committed `uv.lock`; the stage 3 update introduces **no new dependencies**.

After cloning, from the repository directory in CMD:

```cmd
uv python install 3.12
uv sync --locked
copy .env.example .env
docker compose up -d postgres
uv run --locked credit-risk check-env
uv run --locked credit-risk check-db
```

The `.env` file is ignored by Git. Example credentials in `.env.example` are **local-only**. PostgreSQL is bound to loopback on port 55432 by default. Run all CLI commands from the project root.

## Stage 1: raw data and Data Quality

```cmd
uv run --locked credit-risk fetch-data
uv run --locked credit-risk data-quality
```

- `data/raw/uci_350_original.csv` and `data/raw/uci_350_manifest.json` contain the cached source snapshot and provenance/hash metadata. Raw data is excluded from Git.
- `reports/data_quality.md` and `.json` contain missing counts, schema/ID checks, unusual categorical codes and suspicious numeric values.
- A malformed schema or modified snapshot is rejected. Unusual status codes and negative bill balances are **not** silently corrected.

## Stage 2: PostgreSQL loading and SQL feature view

```cmd
uv run --locked credit-risk load-db
uv run --locked credit-risk db-analysis
uv run --locked credit-risk check-features
```

Relational tables: `clients` (one row per client), `monthly_history` (one per client-month, month 1 = April 2005, month 6 = September 2005), `targets` (binary label, separate from predictors). An atomic repeatable load verifies 30,000 clients, 180,000 history records, 30,000 targets and 30,000 SQL feature rows. 

- `sql/001_schema.sql` creates tables and constraints.
- `sql/002_analytical_queries.sql` contains aggregates, JOIN, CTE and window functions `LAG` and `ROW_NUMBER`.
- `sql/003_feature_dataset.sql` creates `ml_feature_dataset` with the 23 original predictor values, in six-month chronological order, and 7 derived features (30 total). The target is not present in the view.
- `src/credit_risk/features/build.py` separately queries `X`, `y`, and `client_ids`, preserving alignment and preventing identifier/target leakage into `X`.

## Stage 3: EDA and statistical inference

**Critical order:** create a permanent stratified split **before** looking at target-dependent EDA. This stage uses the **train partition only**. Validation and test are reserved for model selection and final evaluation in later stages.

```cmd
uv run --locked credit-risk check-features
uv run --locked credit-risk make-splits
uv run --locked credit-risk run-eda
uv run --locked ruff check .
uv run --locked pytest
```

`make-splits` creates exactly 60%/20%/20% stratified client partitions using seed `42` (30,000 clients -> 18,000 / 6,000 / 6,000). It creates:

- `data/processed/client_splits.csv`: client ID and assigned partition.
- `data/processed/client_splits_meta.json`: seed, sizes, fingerprint of sorted client IDs/targets, and SHA-256 of saved split CSV.

Both files are local and ignored by Git. Subsequent runs **reuse the saved assignments**, do not resample, and fail if the labels or saved split file change. Keep them stable for stages 4–6. Back up these two files outside Git if needed for exact reproduction across computers. A fresh machine will reconstruct the same assignments with the same locked dependencies and source data.

`run-eda` requires the saved split. It analyzes only the 18,000 train clients and generates:

| Output | Contents |
|---|---|
| `reports/eda.md` | Train-only distributions, descriptive statistics, prevalence, group comparison, links to PNG charts, limitations |
| `reports/eda_summary.json` | Structured descriptive statistics with count, mean, median, Q25/Q75, sample variance/std, IQR outlier counts |
| `reports/statistics.md` | Two prespecified statistical tests with results and assumptions, 95% Wilson interval |
| `reports/statistics.json` | Machine-readable test statistics, raw and Holm-adjusted p-values, effect sizes |
| `reports/figures/age_histogram.png` | Train age distribution |
| `reports/figures/credit_limit_histogram.png` | Train credit-limit distribution |
| `reports/figures/credit_limit_by_default_boxplot.png` | Train credit limits grouped by outcome |
| `reports/figures/spearman_correlation.png` | Selected train Spearman associations including outcome |
| `reports/figures/default_rate_by_delinquency.png` | Train default rate by number of delinquent months |

**Hypothesis 1:** Chi-square independence of having at least one delinquent month vs default. Reject asymptotic test when any expected cell count is below 5. Phi coefficient describes magnitude. **Hypothesis 2:** two-sided Mann–Whitney U for credit-limit distributions across the two default groups. Report rank-biserial effect size. Correct both p-values by **Holm** (family-wise alpha 0.05). A 95% Wilson interval estimates the train default proportion.

**Statistical cautions:** p-value is not the probability of a true null hypothesis; Mann–Whitney does not automatically test median equality; confidence interval coverage is a repeated-sampling property; correlations are not causation; significance does not imply usefulness for prediction; independent observations and representative sampling are assumptions, not guarantees. Historical Taiwanese credit-card data should not be generalized to modern banking without evidence. Unusual category values and bill balances are preserved, not automatically changed. Numeric fields coded as categories are kept distinct from continuous descriptive variables.

Reports are **generated from the real locally loaded PostgreSQL data**. No metric, conclusion or p-value is hard-coded. Raw data, saved client partitions and fitted models are git-ignored. Reviewed Markdown/JSON reports and the five generated PNG figures can be committed, so GitHub visitors can inspect actual EDA results and charts.

For a notebook view, open `notebooks/01_exploratory_analysis.ipynb` after generating reports; it reuses project functions and outputs instead of implementing a second analysis pipeline.

## Stage 4: fixed baseline models

Run from the repository root after PostgreSQL has been loaded and the stage 3 splits exist. **Do not regenerate the frozen splits.**

```cmd
uv run --locked credit-risk train-baseline
uv run --locked ruff check .
uv run --locked pytest
```

`configs/training.yaml` fixes seed 42, logistic regression C=1.0 and max_iter=2000. `modeling/train.py` reads the existing feature dataset and saved assignments, and fits two independent sklearn pipelines on train (18,000 clients):

- DummyClassifier (`strategy=prior`): returns the training default prevalence, regardless of input. A ranking baseline with no learned feature relationships.
- LogisticRegression (`lbfgs`, default L2 penalty): numeric median imputation and StandardScaler; nominal codes (sex, education, marriage, six repayment statuses and maximum repayment status) use train-fitted most-frequent imputation and one-hot encoding with unknown categories ignored. Remaining features are numeric. No rebalancing or hyperparameter search is performed.

Both pipelines use the same 30 SQL inputs; categorical encoding expands the matrix internally. Null values such as the ratio with a zero denominator are handled by train-fitted imputers. Neither client ID nor the target is a feature. Validation is transformed and predicted without fitting, and the test partition is not scored.

`modeling/evaluate.py` calculates ROC-AUC, average precision, Brier score, precision, recall, F1 and a 2x2 confusion matrix (rows actual, columns predicted, label order 0/1). It selects the threshold maximizing validation F1 separately for each model (highest threshold on exact ties; prediction is positive when probability >= threshold). The report includes train and validation metrics at 0.5 plus validation metrics at the selected threshold. The latter are selection-dependent, not unbiased final estimates. No final model is selected in stage 4. Stage 5 will use train-only cross-validation and a common documented selection policy, then evaluate the final choice once on the untouched test partition.

Generated files:

| File | Contents |
|---|---|
| `reports/baseline.md` | Actual metrics, model comparison, coefficients, limitations and figures |
| `reports/baseline.json` | Machine-readable metrics, configuration, library versions, split hash and feature lists |
| `reports/figures/baseline_validation_roc.png` | Validation ROC curves |
| `reports/figures/baseline_validation_pr.png` | Validation precision-recall curves |
| `reports/figures/baseline_validation_calibration.png` | Validation reliability curves (no calibration model fitted) |
| `artifacts/baseline/dummy.joblib`, `logistic.joblib` | Local fitted pipelines, including preprocessors |
| `artifacts/baseline/metadata.json` | Input schema, configuration, selected thresholds, metrics, split hash and versions |

Reports and figures may be published after review; `artifacts/` remains ignored. Only load locally generated trusted joblib files. Model coefficients are descriptive associations, not causal effects; correlated features and demographic fields require caution. This is an educational baseline, not a lending decision system.

## Stage 5: model comparison and final holdout evaluation

Keep the original frozen splits and the same locked dependencies. This stage does not change the SQL feature schema or baseline configuration. From the repository root:

```cmd
uv run --locked credit-risk check-db
uv run --locked credit-risk compare-models
type reports\comparison.md
```

`compare-models` refits Dummy and the fixed logistic baseline on train, then runs three-fold stratified CV (shuffle=True, seed=42, ROC-AUC scoring) on train only for the two additional models. All preprocessing is inside each CV pipeline and is fitted only on the training part of each fold. Four combinations per new model keep the search small:

| Model | Fixed settings | Search grid |
|---|---|---|
| Random Forest | 120 trees, sqrt features, seed 42 | max_depth: 8 / None; min_samples_leaf: 5 / 20 |
| HistGradientBoosting | 120 iterations, min_samples_leaf=20, early stopping disabled, seed 42 | learning_rate: 0.05 / 0.1; max_leaf_nodes: 15 / 31 |

The best parameters per search are refitted on the full **train** partition. All four models are compared on the same validation clients. Each threshold maximizes validation F1 (highest threshold for ties). Among logistic, forest and boosting, select the highest validation ROC-AUC, then AP, then lower Brier, then fixed order (logistic, forest, boosting). Dummy is the reference, not a candidate. No model improvement is guaranteed. The selected model remains trained on train only; there is no refit using validation. The validation report also includes permutation importance (ROC-AUC decrease, three repeats per original feature; associations, not causality).

The selected fitted pipeline is frozen in `artifacts/selected/selected.joblib`. Its metadata records the input feature order, versions, seed, search and baseline settings, selected threshold, split fingerprint, development-data fingerprint and pipeline SHA-256. Only load trusted local joblib files. The selection command **does not score test**.

Review the comparison report, then run the following exactly once for the final selected pipeline:

```cmd
uv run --locked credit-risk evaluate-test
type reports\final_test.md
```

`evaluate-test` validates the frozen model and metadata, predicts the test partition without fitting, and evaluates using the unchanged validation-selected threshold. It writes a result marker `reports/final_test.json` and refuses subsequent evaluations or new selection in the same checkout. Do not delete the marker to tune against test. If visualization fails after scoring, the JSON still preserves the final metrics. For a clean reproduction on a fresh machine, preserve the published final report as a reference and reconstruct the frozen model in a separate experimental checkout; stage 6 below provides an explicit reconstruction/offline-prediction workflow. A local artifact must be retained for prediction; it is not committed.

Outputs:

- `reports/comparison.md`, `reports/comparison.json`: validation comparison, all CV trials, selection rule and feature importance.
- `reports/final_test.md`, `reports/final_test.json`: final test metrics for the selected pipeline only.
- `reports/figures/comparison_validation_{roc,pr,calibration}.png` and `reports/figures/final_test_{roc,pr,calibration}.png`: ranking and descriptive calibration plots.
- `artifacts/selected/selected.joblib`, `artifacts/selected/metadata.json`: local selected pipeline and its reproducibility metadata.

The final test report is an independent holdout estimate only insofar as the test was not used to design or tune the model; stage 1/2 full-dataset integrity and descriptive SQL checks were not used for model selection. No causal or production lending claims are justified. The fixed train-only historical dataset limits external validity.

## Tests and future stages

```cmd
uv run --locked ruff check .
uv run --locked pytest
```

Unit tests check data integrity, chronology, feature/target separation, deterministic splits and statistical calculations. Stage 3 tests use synthetic data; integration with local PostgreSQL is verified by `make-splits` and `run-eda` CLI runs. GitHub Actions runs unit tests and Ruff, without requiring an external DB.

**Stage 5:** model comparison, train-only CV and frozen final test evaluation implemented; run the commands above to generate real results. **Stage 6:** offline prediction, model card and frozen-model reconstruction are implemented below. No new model-quality claims are made.

## Stage 6: offline prediction, model card and frozen-model reconstruction

The final model is the original stage 5 winner recorded in `reports/comparison.json` and
`reports/final_test.json`. Do **not** rerun `compare-models` or `evaluate-test` after the final report
exists. Do not delete that report to tune the model. Keep the original selected joblib and metadata
locally or in a trusted backup, along with the frozen reports and split files.

### Predict without PostgreSQL

From the repository root, with the original `artifacts/selected/selected.joblib` and `metadata.json`:

```cmd
uv run --locked credit-risk predict --input examples\client.json --output artifacts\predictions\client.json
uv run --locked credit-risk predict --input examples\clients.csv --output artifacts\predictions\clients.csv
type artifacts\predictions\client.json
```

The example clients are synthetic and are not test observations. JSON accepts one object or an array
of objects; CSV accepts a header and any nonempty number of rows. Input must contain all 30 original
SQL features exactly once per record, without ID or target. JSON numbers (not strings or booleans)
are accepted; `null` or an empty CSV cell denotes missing data. Non-finite values, fractional category
codes, unknown fields, duplicate keys/headers and missing columns fail explicitly. Unknown integer
category codes are handled by the original encoder. Input column order is normalized to the stored
schema. No new preprocessing is fitted; the saved Pipeline does all transforms and predicts the
probability of class 1. The output contains `row_number`, `default_probability`, `prediction` and
`threshold`. Output must be a new JSON or CSV file (never overwrite an existing file).

The predictor does not derive aggregates from history or enforce their financial consistency; clients
must supply features defined exactly as in `sql/003_feature_dataset.sql` (see examples). The original
model hash, stored dependency versions and final-report binding are checked before deserializing.
Joblib can execute arbitrary code: only use trusted local artifacts and reports. A checksum is not an
authenticity signature. The input is educational and not suitable for real credit decisions.

### Document the evaluated original model

```cmd
uv run --locked credit-risk model-card
type reports\model_card.md
```

The card is generated directly from the frozen stage 5 reports, including actual validation and
held-out test metrics, threshold, parameters, versions, fingerprints, intended use and limitations.
No scoring or training occurs. Commit the card and reports, not binary model artifacts or client data.

### Restore on a clean checkout without reselecting or scoring test

Use the original revision of the training code, `uv.lock`, published comparison/final reports and
verified source snapshot. Prefer copying the original trusted selected artifact and its metadata;
if unavailable, reconstruct a separate artifact from the frozen configuration:

```cmd
uv sync --locked
if not exist .env copy .env.example .env
docker compose up -d postgres
uv run --locked credit-risk check-db
uv run --locked credit-risk fetch-data
uv run --locked credit-risk load-db
uv run --locked credit-risk make-splits
uv run --locked credit-risk restore-model
uv run --locked credit-risk predict --restored --input examples\client.json --output artifacts\predictions\restored_client.json
```

`make-splits` reuses existing valid files; if absent, deterministic seed 42 recreates them. Restore
checks split/development SHA-256 and dependency versions against the frozen comparison. It fits only
the recorded winner and hyperparameters on train, compares validation metrics at the **unchanged**
threshold (absolute/relative tolerance 1e-9, exact confusion matrix), and refuses mismatches. No search,
model reselection, threshold optimization or test scoring occurs. It writes `artifacts/restored/`
with its own model checksum and original report fingerprints, leaving `artifacts/selected/` and the
original test evaluation untouched. A restored artifact is not claimed byte-identical or independently
test-evaluated. If platform or numerical differences prevent reproduction, retain the original artifact;
do not loosen the tolerance or change the frozen model to match test results.

### Final quality checks

```cmd
uv run --locked ruff check .
uv run --locked pytest
```

The existing GitHub Actions workflow runs Ruff and pytest; unit tests use synthetic data and require
no PostgreSQL. Integration commands above verify data and restore locally. Review the GitHub Actions
run after pushing. The final reports remain the authoritative measured model results; no new quality
claims are made by stage 6. The project is for education, not production lending or real decisions.
