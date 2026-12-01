"""Preprocessing demonstrations, model interpretations, and presentation plots."""
import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.data_utils import FEATURES, SEED
from src.evaluation import BLUE, ORANGE, save_plot
from src.preprocessing import NumericImputer
from src.train import build_pipeline, default_spec, feature_names, folds_for, target


def preprocessing_demos(train, config, tables, plots):
    data = train.sample(min(15000, len(train)), random_state=SEED)
    train_indices, demo_indices = folds_for(data, 3, True)[0]
    donors = data.iloc[train_indices][FEATURES]
    observed = data.iloc[demo_indices][FEATURES]
    rng = np.random.default_rng(SEED)
    mask = observed.notna() & (rng.random(observed.shape) < .07)
    masked = observed.mask(mask)
    before = observed.to_numpy()
    spread = donors.std().replace(0, np.nan).to_numpy()
    rows, distributions, hybrid = [], [], []
    for method, n in [("D1", 5), ("D2", 5), ("D3", 5), ("D4", 3), ("D4", 5), ("D4", 7), ("D5", 5)]:
        start = perf_counter()
        imputer = NumericImputer(method, n, config["reference_size"]).fit(donors)
        fit_time = perf_counter() - start
        start = perf_counter()
        clean = imputer.transform(observed)
        transform_time = perf_counter() - start
        repaired = imputer.transform(masked)
        mae = np.where(mask, abs(repaired - before) / spread, np.nan)
        name = f"{method} (k={n})" if method == "D4" else method
        rows.append({"variant": name, "donor_training_rows": len(donors), "evaluation_rows": len(observed),
                     "reference_rows": imputer.reference_rows_, "missing_before": int(observed.isna().sum().sum()),
                     "missing_after": int(np.isnan(clean).sum()), "masked_observed": int(mask.sum().sum()),
                     "masked_mae_mean_training_sd_units": float(np.nanmean(mae)),
                     "fit_seconds": fit_time, "transform_seconds": transform_time})
        for index, column in enumerate(FEATURES):
            values = clean[:, index]
            distributions.append({"variant": name, "feature": column,
                                  "observed_mean": observed[column].mean(), "imputed_mean": np.mean(values),
                                  "observed_median": observed[column].median(), "imputed_median": np.median(values),
                                  "observed_std": observed[column].std(), "imputed_std": np.std(values, ddof=1),
                                  "masked_mae_original_units": np.mean(np.abs(repaired[:, index][mask[column]]
                                                                             - before[:, index][mask[column]]))
                                  if mask[column].any() else None})
        if method == "D5":
            hybrid = [{"feature": name, "strategy": imputer.strategies_[name], "training_skew": donors[name].skew(),
                       "training_missing_pct": donors[name].isna().mean() * 100,
                       "modal_share": donors[name].value_counts(normalize=True).max()}
                      for name in FEATURES]
        if method == "D2":
            median_demo = clean
    summary = pd.DataFrame(rows)
    summary.to_csv(tables / "imputation_diagnostics.csv", index=False)
    pd.DataFrame(distributions).to_csv(tables / "imputation_distributions.csv", index=False)
    pd.DataFrame(hybrid).to_csv(tables / "hybrid_strategies.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(summary.variant, summary.masked_mae_mean_training_sd_units, color=BLUE)
    axes[0].set_ylabel("Masked MAE (training SD units)")
    axes[1].bar(summary.variant, summary.transform_seconds, color=ORANGE)
    axes[1].set_ylabel("Transformation time (seconds)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=36)
    fig.suptitle("Imputation on a held training fold")
    save_plot(plots, "imputation_comparison")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, feature in zip(axes, ["f4", "f17", "f23"]):
        observed_values = observed[feature].dropna()
        clean_values = median_demo[:, FEATURES.index(feature)]
        for values, label in [(observed_values, "Observed only"), (clean_values, "After median imputation")]:
            sns.ecdfplot(np.sign(values) * np.log1p(np.abs(values)), ax=ax, label=label)
        ax.set_xlabel(f"{feature} (signed log scale)")
    axes[0].legend(fontsize=8)
    save_plot(plots, "imputation_before_after")

    imputed_donors = NumericImputer("D2").fit_transform(donors)
    standard = StandardScaler().fit(imputed_donors)
    minmax = MinMaxScaler().fit(imputed_donors)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, transformed, title in zip(axes, [median_demo, minmax.transform(median_demo),
                                             standard.transform(median_demo)],
                                      ["Original units", "Min-max", "Standardized"]):
        ax.boxplot(transformed[:, [0, 4, 10]], showfliers=False, tick_labels=["f1", "f5", "f11"])
        ax.set_title(title)
    fig.suptitle("Scaling learned on donor rows (box plots omit display outliers)")
    save_plot(plots, "scaling_before_after")

    pca = PCA().fit(standard.transform(imputed_donors))
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    pd.DataFrame({"components": np.arange(1, len(cumulative) + 1), "cumulative_variance": cumulative
                  }).to_csv(tables / "pca_explained_variance.csv", index=False)
    plt.figure(figsize=(8, 4))
    plt.plot(np.arange(1, len(cumulative) + 1), cumulative * 100, marker=".", color=BLUE)
    for threshold in [90, 95, 99]:
        plt.axhline(threshold, linewidth=.7, linestyle="--", color=ORANGE)
    plt.xlabel("Retained components")
    plt.ylabel("Cumulative explained variance (%)")
    save_plot(plots, "pca_explained_variance")


def model_demos(train, config, tables, plots):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fit_rows, hold_rows, size = (30000, 4500, 5000) if config["mode"] == "full" else (6000, 1500, 2200)
    frame = train.sample(min(fit_rows, len(train)), random_state=SEED + 5)
    tr, va = folds_for(frame, 3, True)[0]
    training = frame.iloc[tr]
    validation = frame.iloc[va].iloc[:hold_rows]
    combined, learning = [], []
    for ax, task in zip(axes, ["regression", "classification"]):
        models = pd.read_csv(tables / f"algorithms_{task}.csv")
        cv_scale = "R²" if task == "regression" else "Accuracy"
        ax.barh(models.model, models.cv_mean, xerr=models.cv_std, color=BLUE, alpha=.9)
        ax.invert_yaxis()
        ax.set(xlabel=f"Three-fold validation {cv_scale} (± 1 fold SD)", title=task.capitalize())
        name = "Ridge" if task == "regression" else "Logistic Regression"
        method = models.imputation.iloc[0]
        neighbors = int(models.neighbors.iloc[0])
        for model, variant in [("Random Forest", "original"), ("XGBoost", "original"),
                               ("XGBoost", "engineered"), (name, "original")]:
            spec = {**default_spec(model, method), "configuration": variant, "neighbors": neighbors}
            pipeline = build_pipeline(spec, task, config)
            study = training.iloc[:size]
            pipeline.fit(study[FEATURES], target(study, task))
            names = feature_names(pipeline, study[FEATURES])
            estimator = pipeline.named_steps["model"]
            if hasattr(estimator, "feature_importances_"):
                importance = estimator.feature_importances_
                measure = "impurity" if model == "Random Forest" else "gain"
            else:
                coefs = np.asarray(estimator.coef_)
                importance = coefs if coefs.ndim == 1 else np.mean(np.abs(coefs), axis=0)
                measure = "standardized_coefficient" if coefs.ndim == 1 else "mean_abs_standardized_coefficient"
            combined.extend({"task": task, "model": model, "configuration": variant,
                             "measure": measure, "feature": feature, "importance": value,
                             "fit_rows": len(study)}
                            for feature, value in zip(names, importance))
        final = json.loads((tables / "final_metrics.json").read_text())[task]["spec"]
        for count in sorted(set([int(len(training) * .15), int(len(training) * .42), len(training)])):
            part = training.iloc[:count]
            pipeline = build_pipeline(final, task, config)
            pipeline.fit(part[FEATURES], target(part, task))
            score = r2_score if task == "regression" else accuracy_score
            learning.append({"task": task, "rows": count,
                             "training_score": score(target(part, task), pipeline.predict(part[FEATURES])),
                             "validation_score": score(target(validation, task), pipeline.predict(validation[FEATURES])),
                             "validation_rows": len(validation)})
        out = permutation_importance(pipeline, validation[FEATURES], target(validation, task),
                                     n_repeats=3, random_state=SEED, n_jobs=1,
                                     scoring="r2" if task == "regression" else "accuracy")
        combined.extend({"task": task, "model": final["model"], "configuration": final["configuration"],
                         "measure": "validation_permutation", "feature": feature, "importance": value,
                         "fit_rows": len(training)}
                        for feature, value in zip(FEATURES, out.importances_mean))
    fig.suptitle("Algorithm comparison on common validation folds")
    save_plot(plots, "algorithm_cv_comparison")

    metrics_reg = pd.read_csv(tables / "algorithms_regression.csv").iloc[::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(metrics_reg.model, metrics_reg.cv_rmse, color=BLUE, alpha=.8, label="RMSE")
    plt.barh(metrics_reg.model, metrics_reg.cv_mae, color=ORANGE, label="MAE")
    plt.xlabel("Mean cross-validation error (rank positions)")
    plt.legend()
    save_plot(plots, "regression_error_comparison")
    metrics_class = pd.read_csv(tables / "algorithms_classification.csv")
    metrics_class.set_index("model")[["cv_precision_macro", "cv_recall_macro", "cv_f1_macro"]].rename(
        columns={"cv_precision_macro": "Precision", "cv_recall_macro": "Recall", "cv_f1_macro": "F1"}
        ).plot.barh(figsize=(10, 6))
    plt.gca().invert_yaxis()
    plt.xlabel("Mean cross-validation macro score")
    save_plot(plots, "classification_metric_comparison")
    importance = pd.DataFrame(combined)
    importance.to_csv(tables / "feature_importance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for task, ax in zip(["regression", "classification"], axes):
        subset = importance.loc[importance.task.eq(task) & importance.measure.eq("validation_permutation")]
        highest = subset.nlargest(10, "importance").sort_values("importance")
        ax.barh(highest.feature, highest.importance, color=BLUE)
        ax.set(xlabel="Decrease in validation score after permutation", title=task.capitalize())
    save_plot(plots, "permutation_importance")
    learning = pd.DataFrame(learning)
    learning.to_csv(tables / "learning_curves.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for task, ax in zip(["regression", "classification"], axes):
        part = learning.loc[learning.task.eq(task)]
        ax.plot(part.rows, part.training_score, marker="o", label="Training")
        ax.plot(part.rows, part.validation_score, marker="o", label="Validation")
        ax.set(xlabel="Training records", ylabel="R²" if task == "regression" else "Accuracy")
        ax.legend()
    save_plot(plots, "learning_curves")

    changes = []
    for task in ["regression", "classification"]:
        data = pd.read_csv(tables / f"confirmation_{task}.csv")
        for model, scores in data.groupby("model"):
            original = scores.loc[scores.params.eq("{}") & scores.selection.eq("none")]
            tuned = scores.loc[~scores.params.eq("{}")]
            if len(original) and len(tuned):
                changes.append({"task": task, "model": model, "before": original.cv_mean.iloc[0],
                                "after": tuned.cv_mean.iloc[0], "delta": tuned.cv_mean.iloc[0] - original.cv_mean.iloc[0]})
    changes = pd.DataFrame(changes)
    changes.to_csv(tables / "optimization_before_after.csv", index=False)
    if len(changes):
        plt.figure(figsize=(8, 5))
        sns.barplot(data=changes, y="model", x="delta", hue="task")
        plt.axvline(0, color="gray", linewidth=.8)
        plt.xlabel("Change in confirmation score after tuning")
        save_plot(plots, "optimization_improvement")
    performance_summary(config, tables, plots)


def performance_summary(config, tables, plots):
    final = json.loads((tables / "final_metrics.json").read_text())
    reg, cls = final["regression"], final["classification"]
    title = "Independent test" if config["mode"] == "full" else "QUICK development holdout"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, values, names, label in [
        (axes[0], [reg["r2"], reg["spearman"]], ["R²", "Spearman"], "Regression"),
        (axes[1], [cls["accuracy"], cls["precision_macro"], cls["recall_macro"], cls["f1_macro"]],
         ["Accuracy", "Precision", "Recall", "F1"], "Classification")]:
        ax.bar(names, values, color=BLUE)
        target_max = len(values) - .62 if label == "Regression" else .38
        ax.hlines(.90, -.38, target_max, linestyle="--", color=ORANGE, label="Project target")
        ax.set(ylim=(min(0, min(values)), 1), title=label)
        ax.legend()
    fig.suptitle(f"{title} performance")
    save_plot(plots, "final_performance_summary")
