# Profitability ranking prediction

## Abstract

The study estimates the supplied numerical rank, predicts five ordered rank categories and describes shared cardholder behaviours. FULL completed on the supplied workbook. The FULL independent test measured regression R² of 0.9691, Spearman of 0.9856 and five-class accuracy of 86.52%.

## Introduction and problem statement

A numerical estimate preserves differences in rank positions. Classification tests whether a model can identify one of five fixed bands. Clustering and association rules address structure in the features without using rank for fitting. The rank 1 direction is an assumption because the documentation only defines the features.

## Dataset and EDA

The local workbook supplied 500,000 rows and 25 columns. The PDF and project brief define f1–f23, including revolving balances, cancellations, spending categories, risk scores, credit lines, card activity and engagement. The [data dictionary](../results/tables/full/data_dictionary.csv) records the definitions and roles. The dataset has 500,000 unique ranks across 1 to 500,000, 0 invalid IDs, 0 missing ranks, 0 invalid nonmissing ranks, 0 exact duplicate rows and 0 duplicate IDs. There are 41 exact feature vectors linked to different ranks, covering 138 records.

Across eligible records, 2,317,105 source feature cells were missing and 97.17% of rows had at least one missing feature. Numeric coercion found 0 invalid nonblank feature cells. In training EDA, f23 had the highest missing share (87.82%). The strongest negative Spearman feature relationship was f16 (-0.382) and the strongest positive was f3 (0.433). Zeros and negative measurements were preserved. IQR fences were used to report outliers.

## Data preparation and partitioning

The Excel file was parsed once and cached in Parquet. Float64 keeps source-unit precision for feature-vector duplicate checks and transformations. ID uses int64 and rank uses int32. The supplied feature dictionary integrates metadata with the workbook schema. The workbook is the sole record source.

The split assigns 400,006 records to training and 99,994 to the outer test. Equal feature vectors were grouped before splitting, including records with rank conflicts. Model-directed statistics are based on training records. ID and observed rank are excluded from all feature matrices.

## Missing values and scaling

The five strategies are D1 mean, D2 median, D3 mode, D4 reference-subset KNN and D5 distribution-aware hybrid. The measured D4 k=5 diagnostic used 2,200 training reference rows, took 0.001 seconds to fit and 0.331 seconds to impute 5,001 held training-fold rows. Missing cells in all seven diagnostic configurations fell from 23,538 to zero for this fold. The lowest masked reconstruction error was D2 at 0.615 training SD units. Predictive CV supplied the main shortlist criterion. Hybrid indicators and native boosting missing-value routing were tested separately.

Min-max and standard scaling were fitted in the folds and compared with unscaled inputs for linear and distance-based methods. In the FULL ablation, unscaled Linear SVR and Logistic Regression reached their iteration limits. Their scores describe those unscaled runs at the configured budgets. Histograms and ablations preserve source units or label transformations explicitly.

## Feature engineering and reduction

Fifteen features capture relative spending, account activity, balances and engagement. Undefined ratios remain missing until the pipeline handles them. Log features and missingness indicators are evaluated as separate configurations. Feature reduction evaluates pairwise correlation thresholds, SelectKBest, RFE, forest-based selection and standardized PCA.

- **Regression.** The top configuration used Histogram Gradient Boosting with native missing-value handling and engineered features for a CV score of 0.9274 ± 0.0011. Its matched original-feature control scored 0.9270 ± 0.0014. The best reduction used correlation filtering at 0.85, retaining 22 predictors, with CV 0.8481 ± 0.0037 versus 0.8482 ± 0.0033 for the unreduced control.
- **Classification.** The top configuration used Histogram Gradient Boosting with native missing-value handling and original features for a CV score of 0.7505 ± 0.0038. Its matched original-feature control scored 0.7505 ± 0.0038. The best reduction used correlation filtering at 0.85, retaining 22 predictors, with CV 0.6681 ± 0.0028 versus 0.6693 ± 0.0045 for the unreduced control.

## Regression and classification

Thirteen regression algorithms and nine classification algorithms were benchmarked alongside their dummy baselines. The selected regression pipeline is XGBoost with native missing-value handling and engineered features. The selected classification pipeline is Histogram Gradient Boosting with native missing-value handling and original features. Each final pipeline fitted 400,006 records and was scored on 99,994 records in FULL independent test. The five-class intervals are [1, 100,000], [100,001, 200,000], [200,001, 300,000], [300,001, 400,000] and [400,001, 500,000].

| Metric | Measured | Target | Reached |
| --- | ---: | ---: | --- |
| Regression R² | 0.9691 | 0.90 | Yes |
| Regression Spearman | 0.9856 | 0.90 | Yes |
| Five-class accuracy | 86.52% | 90% | No |

Regression RMSE was 25,403 positions and MAE was 17,224. Classification yielded macro precision 86.56%, recall 86.51%, specificity 96.63% and F1 86.52%. The model-results report gives the full comparisons and explains the target gaps.

## Cross-validation and hyperparameter optimization

Input preparation is fitted inside the pipeline. Broad model comparisons use three group-stratified folds on 50,000 sampled training records. The same seeded folds are shared across models. Searches sample 10 configurations per shortlisted family with three-fold CV on 16,000 training rows. Confirmation uses five folds on 39,999 training rows from groups separate from the search sample. The two-fold scale-up evaluates a 100,000-row training pool before locking the final model choices. Histogram boosting uses training-only comparisons of fixed iteration counts for final refitting on every training row.

## Unsupervised learning

K-Means tested k=2–10. The strongest silhouette setting was k=2 at 0.236 on the sampled silhouette calculation. Ward clustering and DBSCAN used sampled training records, with cluster profiles and noise counts in the results tables. Observed ranks were attached after clustering. Association mining used training quantiles and presence thresholds, a six-item brute-force demonstration and Apriori limited to length three. It returned 36 rules with support of at least 0.025 and confidence of at least 0.25. The highest-lift rule was **Frequent email opens + High revolving balance → High risk score**, with support 0.033, confidence 0.626 and lift 2.52. Associations describe co-occurrence.

## Limitations, conclusion and future scope

Source definitions cover cardholder activities and omit realized profit, feature collection dates and rank construction. The test split estimates generalization within the supplied population. A later-cohort validation would test performance over time. Heterogeneous records can share an identical feature vector, which creates irreducible ambiguity for that input. IQR outliers and importance results are descriptive. A future study with verified label direction, measurement dates and an independent cohort could test portability and the calibration of ordinal boundaries.

See [Model Results](Model_Results.md) for metrics and [Viva Questions](Viva_Questions.md) for the oral examination guide.
