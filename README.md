# Profitability Ranking Prediction Using Machine Learning

This project estimates a supplied reference-population rank from 23 variables describing cardholder behaviour. It also predicts five ordered rank categories and explores behavioural clusters and item associations. The source contains no realized profit amounts, outcome dates, or documentation of which rank direction means higher profitability. The project assumes lower ranks represent higher profitability.

Start with the notebooks in numeric order. Each notebook uses the same Python modules and saved evidence as the command-line workflow.

## Set up and run

Use Python 3.12, 64-bit. On macOS install the OpenMP runtime for XGBoost with `brew install libomp`. On Windows use the standard 64-bit Python installer. Run the commands from this project directory.

```text
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or `.venv\Scripts\Activate.ps1` in PowerShell. Install the dependencies and run the project with these commands.

```text
python -m pip install -r requirements.txt
python run_project.py --mode quick --xlsx "/path/to/Company_Profit_Ranking.xlsx"
python run_project.py --mode full
python -m jupyterlab
```

The first run reads the original file in place. You can also put a copy under `data/raw/`. Subsequent commands use the Parquet cache. Rerun the same command to reuse completed experiment checkpoints. For a different dataset or a clean experiment after changing modeling code, start with a fresh project output directory or separately move aside the generated cache, result, and model folders. Keep matching outputs from the same run together. Python dependencies and trained model versions must match when loading joblib files.

QUICK uses smaller fold samples and a development holdout within outer training. FULL expands the comparison, uses 10 randomized candidates per shortlisted algorithm and five-fold confirmation, then fits the two locked pipelines on all eligible outer training rows. Final histogram boosting uses the iteration count compared on training-only scale-up folds, with no internal validation holdback. Both are CPU-only. Runtime varies by laptop. The runner detects RAM and CPU count, caps native threads and workers, and uses smaller comparisons on lower-memory machines. `--workers 2` further limits concurrent computation. Disk usage includes the virtual environment, a compressed Parquet cache, comparison checkpoints, figures and model artifacts.

A fresh Git clone contains the source code, notebooks, reports, and aggregate results. Use your local workbook and the commands above to create the data cache and fitted pipelines before executing the notebooks.

## Project map

| Directory | Contents |
| --- | --- |
| `data/raw/` and `data/processed/` | Optional raw input location, cached numeric records, input audit, and fixed split assignments |
| `notebooks/` | Eight interactive lessons with reproducible code and saved results |
| `src/` | Ingestion, preprocessing, metrics, training, prediction, clustering, association rules, and reporting figures |
| `models/quick/`, `models/full/` | Separate fitted regression and classification joblib files |
| `results/tables/`, `results/plots/` | CSV and JSON evidence and PNG figures, each under its mode |
| `reports/` | Project summary, model results, and viva questions |

Read [Project Summary](reports/Project_Summary.md) for the methodology and [Model Results](reports/Model_Results.md) for measured results and the performance targets. See the generated `data_dictionary.csv` for the 23 supplied feature descriptions.

## Data and leakage controls

The workbook schema is `id`, `f1` through `f23`, and `rank`. Coercion handles scientific notation in numeric strings and logs unparseable feature cells. Invalid IDs or ranks are excluded from supervised analysis. Valid target ranks are preserved. Blank cells remain missing until fold-fitted processing. Negative values and zeros are retained. IQR thresholds serve as descriptive flags.

Equal feature vectors and repeated IDs, if present, are joined into groups. The outer holdout keeps entire groups together and seeks a 20% test allocation in each fixed category. Cross-validation uses the same seeded, group-aware stratified folds across comparable models. Target ranks and IDs are excluded from feature matrices. Every learned preprocessing and selection step fits within its training fold. Model-directed EDA uses training rows.

Fixed labels run from Very High (1–100,000) through High (100,001–200,000), Medium (200,001–300,000), Low (300,001–400,000), and Very Low (400,001–500,000). Category boundaries come from the verified rank domain and are fixed before fitting.

## Experiments

- **Imputation and scaling.** D1 mean, D2 median, D3 most frequent, D4 standardized reference-subset KNN, and D5 distribution-aware hybrid. Hybrid indicators compare whether missingness carries signal. Predictive results drive the imputer shortlist, with fold stability and runtime as tie-breakers. A separate masked-cell experiment measures reconstruction quality. Standard and min-max scalers are compared with unscaled features on distance-based and linear models. Tree methods use source units.
- **Feature engineering and selection.** Fifteen candidate features summarize spending, card activity, rewards, lending and engagement. Ratios with undefined denominators become missing. Signed or nonnegative log features and missingness indicators are separate configurations. Correlation filtering, univariate SelectKBest, RFE, forest importance and PCA are tested against a common original-feature control.
- **Regression.** The mean dummy establishes a baseline. A one-predictor linear fit, multiple linear fit and degree-two polynomial fit show increasing flexibility. Ridge uses L2 regularization, Lasso uses L1, and Elastic Net mixes both. Decision Trees split on impurity, Random Forests average trees, AdaBoost reweights hard cases, XGBoost and Histogram Gradient Boosting fit successive histogram-based trees, and KNN averages nearby ranks. Linear SVR fits an epsilon-insensitive linear model. Selected solvers fit the rank on a training-scaled target and return predictions in source rank units.
- **Classification.** A prior dummy establishes a baseline. Logistic Regression estimates class probabilities, Gaussian Naive Bayes models feature distributions by class, KNN votes by distance, and Linear SVM learns separating margins. Decision Tree, Random Forest, AdaBoost, XGBoost and Histogram Gradient Boosting provide nonlinear classifiers. ROC-AUC is based on probabilities for supported estimators.
- **Unsupervised learning.** K-Means partitions standardized vectors, Ward agglomeration constructs a hierarchy and DBSCAN finds dense regions with noise. Rank enters only during descriptive interpretation. A small brute-force itemset enumerator illustrates the comparison with Apriori's support pruning. The full Apriori lesson measures support, confidence, and lift on binary training-derived items.

Inspect comparison tables for actual fold counts, sample sizes, training scores, timings, metrics and parameters. R² measures squared-error improvement over the mean baseline. Spearman measures ordering, and RMSE and MAE measure error in rank positions. The percentages within 5,000 and 25,000 rank positions are regression tolerances. Classification uses exact five-category match, macro precision, macro recall, one-vs-rest specificity, macro F1 and ordinal errors. Cross-validation tables contain training-fold validation results. The FULL final tables contain independent test performance.

## Predict a new file

```text
python -m src.predict new_records.csv predictions.csv --mode full
python -m src.predict new_records.xlsx predictions.csv --mode full
```

Input needs all 23 feature columns in any order. Optional `id` is preserved. If ID is absent, row numbers identify predictions. With an optional valid `rank`, the output also includes the observed rank and absolute rank error. The predictions themselves use only the 23 inputs. The CSV reports the unrounded numerical estimate on the training reference scale, a category from the independently trained classifier, class probabilities when available, and deterministic relative rank in the supplied batch. Ties in estimated global rank use input order for batch ranking. Estimates can lie outside the historical range for some model families. Any comparison with the source rank scale should use the numerical estimate.

Keep input files, data caches and record-level predictions local. Load joblib models only from a trusted source.
