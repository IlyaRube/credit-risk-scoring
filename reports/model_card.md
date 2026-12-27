# Model card: Credit Risk Scoring System

## Intended use

Educational offline binary classification of next-month credit card default. Output is an estimated probability of class 1 and a threshold-based label. **Not for real lending, credit approval, pricing or other decisions about people.**

## Data and training

- UCI Default of Credit Card Clients, dataset 350; I-Cheng Yeh; [DOI](https://doi.org/10.24432/C55S3H); CC BY 4.0.
- Historical Taiwanese credit card clients; payment history April–September 2005. Target: default at the next payment (0/1).
- Source CSV and SHA-256 manifest; PostgreSQL normalized tables and SQL feature view. 30 input features; client ID and target excluded.
- Stratified client split (seed 42): train 18,000, validation 6,000, test 6,000.
- Numeric median imputation and scaling; categorical most-frequent imputation and one-hot encoding with unknown categories ignored. Original category codes retained. Preprocessing fitted on train (within each CV training fold for search).

## Model and selection

- Selected algorithm: `hist_gradient_boosting`.
- Recorded parameters: `{"model__learning_rate": 0.05, "model__max_leaf_nodes": 15}`.
- Fixed search settings: `{"boosting_early_stopping": false, "boosting_max_iter": 120, "boosting_min_samples_leaf": 20, "folds": 3, "grids": {"hist_gradient_boosting": {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [15, 31]}, "random_forest": {"model__max_depth": [8, null], "model__min_samples_leaf": [5, 20]}}, "random_forest_max_features": "sqrt", "random_forest_n_estimators": 120, "scoring": "roc_auc"}`.
- Selection: Highest validation ROC-AUC, then AP, then lower Brier, then fixed candidate order.
- Fixed classification threshold: `0.26101717168431732`; maximizes validation F1. No test tuning or recalibration.
- Original pipeline remains fitted on train only; test evaluated once at stage 5.

## Evaluation

| Metric | Validation | Independent test |
|---|---:|---:|
| roc_auc | 0.777227 | 0.790371 |
| average_precision | 0.541335 | 0.580091 |
| precision | 0.509576 | 0.520320 |
| recall | 0.561417 | 0.588546 |
| f1 | 0.534242 | 0.552334 |
| brier_score | 0.137266 | 0.131477 |

Test default prevalence: 0.221167.
Test confusion matrix (actual rows, predicted columns, 0/1): `[[3953, 720], [546, 781]]`.
See [comparison](comparison.md) and [final test](final_test.md) for full results. Validation metrics are selection-dependent. ROC-AUC is ranking quality, not accuracy. The calibration graph is descriptive; probabilities have not been separately calibrated.

## Limitations, fairness and model risk

- Historical data from one geography/time period; no external or prospective validation. Population drift and new underwriting policies may invalidate results.
- Sex, age, education and marital status may encode demographic bias or proxies. No subgroup fairness audit or legal/compliance assessment has been performed.
- Unusual category codes and negative bills are retained; missing features are imputed. Unknown categories are ignored by the encoder; this does not establish suitability for out-of-domain data.
- Engineered aggregates may be correlated; importance is associative, not causal. The small difference between top validation models is not a demonstrated statistically significant improvement.
- No business cost optimization, production monitoring, security certification or lending authorization.

## Reproducibility and artifact identity

- Original evaluated pipeline SHA-256: `1370a751a6147bed4c257c0d9f1da328b02131df902fff44d6d92dd31009f3f7`.
- Frozen split SHA-256: `0daf2582496a2db65d60eedad81126db12c7f95e8535fdb906e1cd83494042cd`.
- Development-data SHA-256: `34baab4cf31f2d47fab0591a64c597e8603bd05ad53e4579193e0b7b3391411c`.
- Library versions: `{"joblib": "1.6.0", "numpy": "2.5.4", "pandas": "3.1.0", "scikit-learn": "1.9.1"}`.
- Restore uses the frozen winner and parameters, fits on the original train partition, and checks validation metrics at the original threshold. It never re-scores test. A reconstructed artifact has its own hash and is not claimed byte-identical to the evaluated original.
- Only deserialize locally produced trusted joblib artifacts. Checksums are integrity checks, not signatures.

## Input contract

All 30 named model features must be supplied; null is allowed for missing values. CSV empty fields mean missing. No ID or target in input. Numeric category codes must be integers. Monthly aggregates must be computed consistently with the SQL view; the predictor does not derive them.

`limit_bal`, `sex`, `education`, `marriage`, `age`, `repayment_status_m1`, `repayment_status_m2`, `repayment_status_m3`, `repayment_status_m4`, `repayment_status_m5`, `repayment_status_m6`, `bill_amount_m1`, `bill_amount_m2`, `bill_amount_m3`, `bill_amount_m4`, `bill_amount_m5`, `bill_amount_m6`, `payment_amount_m1`, `payment_amount_m2`, `payment_amount_m3`, `payment_amount_m4`, `payment_amount_m5`, `payment_amount_m6`, `max_repayment_status`, `delinquent_month_count`, `avg_bill_amount`, `avg_payment_amount`, `total_payment_amount`, `bill_amount_change_6m`, `payment_to_abs_bill_ratio`
