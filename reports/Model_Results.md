# Model results

## FULL independent test

- **Numerical rank.** The selected pipeline uses XGBoost with native missing-value handling and engineered features. R² 0.9691, Spearman 0.9856, Pearson 0.9844, sampled Kendall 0.9048, MAE 17,224 positions, RMSE 25,403 positions and MSE 645,315,968 positions². The share within 5,000 positions was 23.98%. The share within 25,000 positions was 77.96%. Top-decile precision was 91.62% and recall was 82.48%.
- **Five-category prediction.** The selected pipeline uses Histogram Gradient Boosting with native missing-value handling and original features. Accuracy 86.52%, balanced accuracy 86.51%, macro precision 86.56%, macro recall 86.51%, macro specificity 96.63%, macro F1 86.52% and weighted F1 86.53%. Within-one-category agreement was 99.50%, class MAE was 0.141, and quadratic weighted kappa was 0.961. The macro one-vs-rest ROC AUC was 0.9822.
- **Training and scoring.** Each pipeline received 400,006 training rows and was scored on 99,994 held rows. Regression fit took 13.63 seconds and predictions 0.42 seconds. Classification fit took 51.24 seconds and predictions 2.91 seconds. Prediction times cover numerical ranks and category labels.

| Metric | Measured | Target | Reached |
| --- | ---: | ---: | --- |
| Regression R² | 0.9691 | 0.90 | Yes |
| Regression Spearman | 0.9856 | 0.90 | Yes |
| Five-class accuracy | 86.52% | 90% | No |

The QUICK workflow fitted 16,000 rows per model and scored 8,001 rows in a separate development holdout drawn from outer training. It measured regression R² 0.9260, Spearman 0.9651 and five-class accuracy 75.34%.

## Three-fold algorithm comparison

All algorithms within each task use the same sampled validation folds. Fit times are mean seconds per fold. The machine-readable CSVs include training scores, fold counts, feature counts and hyperparameters.

### Regression (CV R²)

| Model | CV mean ± SD | MAE | RMSE | Spearman | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Histogram Gradient Boosting | 0.8603 ± 0.0001 | 36,384 | 53,946 | 0.9289 | 0.47 |
| XGBoost | 0.8470 ± 0.0004 | 39,645 | 56,470 | 0.9248 | 0.23 |
| Random Forest | 0.8171 ± 0.0027 | 43,305 | 61,730 | 0.9034 | 2.70 |
| KNN | 0.7643 ± 0.0012 | 50,228 | 70,082 | 0.8719 | 0.02 |
| Decision Tree | 0.7287 ± 0.0040 | 54,188 | 75,179 | 0.8490 | 0.19 |
| Ridge | 0.6178 ± 0.0035 | 72,117 | 89,234 | 0.7951 | 0.02 |
| Multiple Linear | 0.6178 ± 0.0035 | 72,114 | 89,234 | 0.7951 | 0.02 |
| Lasso | 0.6178 ± 0.0034 | 72,176 | 89,238 | 0.7952 | 0.02 |
| Elastic Net | 0.6178 ± 0.0034 | 72,180 | 89,239 | 0.7952 | 0.02 |
| Linear SVR | 0.6076 ± 0.0056 | 70,952 | 90,416 | 0.7876 | 0.07 |
| AdaBoost | 0.5546 ± 0.0033 | 80,240 | 96,332 | 0.8168 | 3.89 |
| Polynomial | 0.3801 ± 0.0009 | 94,217 | 113,652 | 0.5484 | 0.03 |
| Simple Linear | 0.1834 ± 0.0017 | 110,413 | 130,442 | 0.2581 | 0.02 |
| Dummy | -0.0000 ± 0.0000 | 124,891 | 144,347 | — | 0.02 |

### Classification (CV accuracy)

| Model | CV mean ± SD | Macro precision | Macro recall | Macro F1 | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Histogram Gradient Boosting | 0.7162 ± 0.0031 | 0.7174 | 0.7162 | 0.7161 | 2.49 |
| XGBoost | 0.6774 ± 0.0019 | 0.6783 | 0.6773 | 0.6766 | 1.20 |
| Random Forest | 0.6609 ± 0.0012 | 0.6607 | 0.6607 | 0.6599 | 0.84 |
| KNN | 0.6131 ± 0.0005 | 0.6147 | 0.6130 | 0.6135 | 0.03 |
| Decision Tree | 0.5899 ± 0.0023 | 0.6048 | 0.5897 | 0.5917 | 0.22 |
| AdaBoost | 0.5418 ± 0.0023 | 0.5679 | 0.5416 | 0.5471 | 3.78 |
| Logistic Regression | 0.5229 ± 0.0023 | 0.5159 | 0.5226 | 0.5176 | 0.08 |
| Linear SVM | 0.4990 ± 0.0009 | 0.4642 | 0.4985 | 0.4692 | 0.24 |
| Gaussian Naive Bayes | 0.3739 ± 0.0035 | 0.3871 | 0.3733 | 0.3281 | 0.02 |
| Dummy | 0.2012 ± 0.0000 | 0.0402 | 0.2000 | 0.0670 | 0.02 |

## Feature and tuning ablations

- **Regression.** The top configuration used Histogram Gradient Boosting with native missing-value handling and engineered features for a CV score of 0.9274 ± 0.0011. Its matched original-feature control scored 0.9270 ± 0.0014. The best reduction used correlation filtering at 0.85, retaining 22 predictors, with CV 0.8481 ± 0.0037 versus 0.8482 ± 0.0033 for the unreduced control.
- **Classification.** The top configuration used Histogram Gradient Boosting with native missing-value handling and original features for a CV score of 0.7505 ± 0.0038. Its matched original-feature control scored 0.7505 ± 0.0038. The best reduction used correlation filtering at 0.85, retaining 22 predictors, with CV 0.6681 ± 0.0028 versus 0.6693 ± 0.0045 for the unreduced control.

Matched tuned and untuned confirmation scores are in [optimization_before_after.csv](../results/tables/full/optimization_before_after.csv). The full artifact tables include all candidates. Validation permutation on a training-only holdout emphasized f11, f1, f2, f23, f3 for regression and f11, f2, f1, f5, f14 for classification. Gain, impurity importance and standardized coefficients are available in [feature_importance.csv](../results/tables/full/feature_importance.csv).

## Interpretation

Boosted trees can combine nonlinear splits across risk, spending, benefit use, engagement, and missingness patterns. That flexibility is consistent with their advantage over the linear baselines in the common-fold comparisons. The high Spearman score indicates strong recovery of overall ordering. Rank errors near fixed category boundaries still change exact class labels. The 99.50% within-one-category rate and confusion matrix show how frequently disagreements are local. Matching feature vectors with conflicting ranks and the absence of the original ranking formula limit interpretation of attainable accuracy. The achieved scores measure prediction within the supplied cohort.

## Verification and artifacts

The workflow keeps a fixed outer partition and evaluates the locked pipelines on the assigned holdout for each mode. Local verification covered all notebook executions, pipeline reloads, CSV and Excel inputs, shuffled feature columns, missing values, schema errors, leading-zero CSV IDs, and deterministic batch ordering. See [regression and classification metrics](../results/tables/full/final_metrics.json), [confusion counts](../results/tables/full/final_confusion.csv), [classification report](../results/tables/full/final_classification_report.csv) and the [PNG figures](../results/plots/full/). Per-model classification confusion tables and reports use out-of-fold predictions. The holdout report is saved separately. Model files are under [models/full](../models/full/).
