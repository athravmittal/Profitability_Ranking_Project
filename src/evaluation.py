"""Metrics and plots. Headline comparisons use validation and one final holdout."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn import metrics as m

from src.data_utils import (CLASSES, DESCRIPTIONS, FEATURES, RANK_MAX, RANK_MIN,
                            SEED, categories)

sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
BLUE = "#236086"
ORANGE = "#b45429"


def save_plot(directory, name):
    plt.tight_layout()
    plt.savefig(Path(directory) / f"{name}.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    plt.close()


def regression_metrics(y, prediction, predictors=None):
    y, prediction = np.asarray(y), np.asarray(prediction)
    error = np.abs(y - prediction)
    span = RANK_MAX - RANK_MIN + 1
    top = RANK_MIN - 1 + span // 10
    sample = np.random.default_rng(SEED).choice(len(y), min(5000, len(y)), replace=False)
    variable = np.ptp(prediction) > 0 and np.ptp(y) > 0
    r2 = m.r2_score(y, prediction)
    return {
        "r2": r2, "adjusted_r2": (1 - (1 - r2) * (len(y) - 1) / (len(y) - predictors - 1)
                                  if predictors and len(y) > predictors + 1 else None),
        "mae": m.mean_absolute_error(y, prediction), "mse": m.mean_squared_error(y, prediction),
        "rmse": m.root_mean_squared_error(y, prediction),
        "pearson": pearsonr(y, prediction).statistic if variable else None,
        "spearman": spearmanr(y, prediction).statistic if variable else None,
        "kendall_sampled": (kendalltau(y[sample], prediction[sample]).statistic
                            if variable and np.ptp(prediction[sample]) > 0 else None),
        "within_1pct": (error <= .01 * span).mean(), "within_5pct": (error <= .05 * span).mean(),
        "top_decile_precision": m.precision_score(y <= top, prediction <= top, zero_division=0),
        "top_decile_recall": m.recall_score(y <= top, prediction <= top, zero_division=0),
    }


def classification_metrics(y, prediction, probability=None):
    labels = np.arange(5)
    counts = m.confusion_matrix(y, prediction, labels=labels)
    tp = counts.diagonal()
    fn = counts.sum(axis=1) - tp
    fp = counts.sum(axis=0) - tp
    tn = counts.sum() - tp - fn - fp
    specificity = np.divide(tn, tn + fp, out=np.zeros(5), where=(tn + fp) > 0)
    return {
        "accuracy": m.accuracy_score(y, prediction),
        "balanced_accuracy": m.balanced_accuracy_score(y, prediction),
        "precision_macro": m.precision_score(y, prediction, labels=labels, average="macro", zero_division=0),
        "recall_macro": m.recall_score(y, prediction, labels=labels, average="macro", zero_division=0),
        "specificity_macro": specificity.mean(),
        "f1_macro": m.f1_score(y, prediction, labels=labels, average="macro", zero_division=0),
        "f1_weighted": m.f1_score(y, prediction, labels=labels, average="weighted", zero_division=0),
        "within_one_class": np.mean(np.abs(np.asarray(y) - prediction) <= 1),
        "category_mae": m.mean_absolute_error(y, prediction),
        "quadratic_kappa": m.cohen_kappa_score(y, prediction, labels=labels, weights="quadratic"),
        "roc_auc_ovr_macro": (m.roc_auc_score(y, probability, labels=labels,
                                            multi_class="ovr", average="macro")
                              if probability is not None and len(np.unique(y)) == 5 else None),
    }


def eda(train, audit, tables, plots):
    """Use training records for all distributions and target relationships."""
    X = train[FEATURES]
    summary = pd.DataFrame({
        "dtype": X.dtypes.astype(str), "nonmissing": X.count(),
        "missing": X.isna().sum(), "missing_pct": X.isna().mean() * 100,
        "unique": X.nunique(), "min": X.min(), "max": X.max(), "mean": X.mean(),
        "median": X.median(), "mode": X.apply(lambda col: col.mode().iloc[0] if col.notna().any() else np.nan),
        "std": X.std(), "skewness": X.skew(), "zero_pct": X.eq(0).mean() * 100,
        "negative_pct": X.lt(0).mean() * 100,
    })
    q1, q3 = X.quantile(.25), X.quantile(.75)
    summary["iqr_lower"] = q1 - 1.5 * (q3 - q1)
    summary["iqr_upper"] = q3 + 1.5 * (q3 - q1)
    summary["iqr_outliers"] = (X.lt(summary.iqr_lower) | X.gt(summary.iqr_upper)).sum()
    summary.to_csv(tables / "eda_feature_statistics.csv", index_label="feature")
    pd.DataFrame({"feature": ["id", *FEATURES, "rank"],
                  "description": ["Record identifier", *DESCRIPTIONS, "Observed reference-population rank"],
                  "role": ["identifier", *(["predictor"] * 23), "target"]
                  }).to_csv(tables / "data_dictionary.csv", index=False)
    train["rank"].describe().to_csv(tables / "eda_rank_statistics.csv")
    correlations = {}
    columns = FEATURES + ["rank"]
    for method in ["pearson", "spearman"]:
        matrix = train[columns].corr(method=method)
        matrix.to_csv(tables / f"eda_{method}.csv")
        correlations[method] = matrix["rank"].loc[FEATURES]
    pd.DataFrame(correlations).to_csv(tables / "eda_rank_correlations.csv", index_label="feature")
    sample = train.sample(min(7000, len(train)), random_state=SEED)
    plt.figure(figsize=(11, 4))
    summary.missing_pct.plot.bar(color=BLUE)
    plt.ylabel("Missing training cells (%)")
    plt.title("Missing observations by feature")
    save_plot(plots, "eda_missing")
    plt.figure(figsize=(12, 5))
    sns.heatmap(sample[FEATURES].iloc[:150].isna(), cmap=["#e3ebef", BLUE],
                cbar=False, yticklabels=False)
    plt.ylabel("Sampled training records")
    plt.title("Dark cells indicate missing observations")
    save_plot(plots, "eda_missing_heatmap")

    fig, axes = plt.subplots(5, 5, figsize=(15, 11))
    for name, ax in zip(FEATURES, axes.flat):
        # Signed display for long tails. Statistics retain original units.
        values = sample[name].dropna()
        ax.hist(np.sign(values) * np.log1p(values.abs()), bins=29, color=BLUE)
        ax.set_title(name)
    for ax in list(axes.flat)[23:]:
        ax.set_visible(False)
    fig.suptitle("Feature distributions on signed log(1 + |value|) axes")
    save_plot(plots, "eda_feature_histograms")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for name, ax in zip(["f1", "f4", "f5", "f11", "f17", "f21"], axes.flat):
        sns.boxplot(x=sample[name], ax=ax, color="#80b5cf", flierprops={"markersize": 1.5})
    fig.suptitle("Sampled feature box plots in source units")
    save_plot(plots, "eda_boxplots")
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix.loc[FEATURES, FEATURES], cmap="vlag", center=0, vmin=-1, vmax=1)
    plt.title("Training feature correlations (Spearman)")
    save_plot(plots, "eda_correlation_heatmap")
    plt.figure(figsize=(8, 5))
    rank_corr = correlations["spearman"].sort_values()
    strongest = pd.concat([rank_corr[rank_corr.lt(0)].head(6), rank_corr[rank_corr.gt(0)].tail(6)])
    strongest.plot.barh(color=[ORANGE if value < 0 else BLUE for value in strongest])
    plt.xlabel("Spearman correlation with rank")
    save_plot(plots, "eda_rank_correlations")
    plt.figure(figsize=(8, 4))
    sns.histplot(train["rank"], bins=30, color=BLUE)
    plt.xlabel("Observed rank")
    plt.title("Training rank distribution")
    save_plot(plots, "eda_rank_histogram")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, label, ax in [("f5", "Total spending", axes[0]), ("f11", "Risk score", axes[1])]:
        values = sample[name]
        ax.scatter(np.sign(values) * np.log1p(values.abs()), sample["rank"], s=5, alpha=.27)
        ax.set(xlabel=f"{label} (signed log scale)", ylabel="Observed rank")
    save_plot(plots, "eda_spending_risk_rank")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for name, ax in zip(["f1", "f5", "f11"], axes):
        values = sample[name]
        sns.boxplot(x=np.array(CLASSES)[categories(sample["rank"])],
                    y=np.sign(values) * np.log1p(values.abs()), order=CLASSES,
                    showfliers=False, color="#80b5cf", ax=ax)
        ax.set(ylabel=f"{name} (signed log scale)", xlabel="")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Feature distributions by training profitability category")
    save_plot(plots, "eda_category_distributions")


def confusion_outputs(y, pred, tables, plots, key):
    cm = m.confusion_matrix(y, pred, labels=range(5))
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        tables / f"{key}_confusion.csv", index_label="actual")
    report = m.classification_report(y, pred, labels=range(5), target_names=CLASSES,
                                     zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(tables / f"{key}_classification_report.csv")
    if plots is not None:
        plt.figure(figsize=(8, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
        plt.xlabel("Predicted category")
        plt.ylabel("Observed category")
        plt.title(key.replace("_", " ").capitalize())
        save_plot(plots, f"{key}_confusion")


def final_plots(y, pred, yc, proba, plots, label="Independent test"):
    data = pd.DataFrame({"Actual rank": y, "Predicted rank": pred})
    data["Residual (actual minus predicted)"] = y - pred
    sample = data.sample(min(6500, len(data)), random_state=SEED)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(data=sample, x="Actual rank", y="Predicted rank", s=8, alpha=.28, ax=axes[0])
    axes[0].plot([RANK_MIN, RANK_MAX], [RANK_MIN, RANK_MAX], color=ORANGE)
    sns.scatterplot(data=sample, x="Predicted rank", y="Residual (actual minus predicted)",
                    s=8, alpha=.28, ax=axes[1])
    axes[1].axhline(0, color=ORANGE)
    save_plot(plots, "final_rank_fit")
    plt.figure(figsize=(8, 4))
    sns.histplot(data["Residual (actual minus predicted)"], bins=50, color=BLUE)
    save_plot(plots, "final_residual_distribution")
    if proba is not None:
        plt.figure(figsize=(7, 5))
        for category, name in enumerate(CLASSES):
            m.RocCurveDisplay.from_predictions(yc == category, proba[:, category],
                                               name=name, ax=plt.gca())
        plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
        plt.title(f"{label} ROC by category (one versus rest)")
        save_plot(plots, "final_multiclass_roc")
