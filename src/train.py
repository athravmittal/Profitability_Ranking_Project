"""Staged, checkpointed training. Model selection sees training partitions only."""
from hashlib import sha256
from time import perf_counter
import json
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.data_utils import (CLASSES, FEATURES, ROOT, SEED, categories,
                            write_json)
from src.evaluation import classification_metrics, confusion_outputs, final_plots, regression_metrics
from src.preprocessing import make_pipeline


def options(mode, workers=None):
    full = mode == "full"
    ram = psutil.virtual_memory().total / 2**30
    cpus = psutil.cpu_count(logical=False) or psutil.cpu_count() or 1
    cap = max(1, min(4, cpus, int(ram // 3) or 1))
    return {
        "mode": mode, "ram_gib": round(ram, 2), "cpu_cores": cpus,
        "workers": min(workers or cap, cap), "imputation_rows": 9000 if full else 2400,
        "comparison_rows": (50000 if ram >= 10 else 30000) if full else 4500,
        "engineering_rows": 24000 if full else 3500,
        "selection_rows": 16000 if full else 3000,
        "tuning_rows": 16000 if full else 3300,
        "confirmation_rows": 40000 if full else 4000,
        "scaleup_rows": 100000 if full else 0,
        "final_train_limit": None if full else 16000, "tuning_iterations": 10 if full else 2,
        "reference_size": 2200 if full else 2000,
    }


def model_library(task, workers):
    if task == "regression":
        regressors = {
            "Dummy": DummyRegressor(),
            "Simple Linear": LinearRegression(),
            "Multiple Linear": LinearRegression(),
            "Polynomial": LinearRegression(),
            "Ridge": Ridge(alpha=10),
            "Lasso": Lasso(alpha=.0005, max_iter=2000),
            "Elastic Net": ElasticNet(alpha=.001, l1_ratio=.5, max_iter=2000),
            "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=SEED),
            "Random Forest": RandomForestRegressor(n_estimators=70, max_depth=15, min_samples_leaf=5,
                                                   n_jobs=workers, random_state=SEED),
            "AdaBoost": AdaBoostRegressor(DecisionTreeRegressor(max_depth=4, random_state=SEED),
                                         n_estimators=60, learning_rate=.15, random_state=SEED),
            "XGBoost": XGBRegressor(tree_method="hist", n_estimators=230, max_depth=5, learning_rate=.085,
                                    subsample=.9, colsample_bytree=.9, n_jobs=workers, random_state=SEED,
                                    objective="reg:squarederror"),
            "KNN": KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=1),
            "Linear SVR": LinearSVR(C=.01, epsilon=.04, dual="auto", max_iter=6000, random_state=SEED),
            "Histogram Gradient Boosting": HistGradientBoostingRegressor(max_iter=240, learning_rate=.09,
                                                                         random_state=SEED),
        }
        for name in ["Lasso", "Elastic Net", "Linear SVR"]:
            regressors[name] = TransformedTargetRegressor(regressor=regressors[name],
                                                           transformer=MinMaxScaler())
        return regressors
    return {
        "Dummy": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=400, random_state=SEED),
        "Gaussian Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=1),
        "Linear SVM": LinearSVC(C=.03, dual="auto", max_iter=5000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=15, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=70, max_depth=15, min_samples_leaf=5,
                                                n_jobs=workers, random_state=SEED),
        "AdaBoost": AdaBoostClassifier(DecisionTreeClassifier(max_depth=3, random_state=SEED),
                                      n_estimators=60, learning_rate=.20, random_state=SEED),
        "XGBoost": XGBClassifier(tree_method="hist", n_estimators=180, max_depth=5, learning_rate=.09,
                                 subsample=.9, colsample_bytree=.9, n_jobs=workers, random_state=SEED,
                                 objective="multi:softprob"),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(max_iter=180, learning_rate=.10,
                                                                      random_state=SEED),
    }


SEARCH = {
    "Random Forest": {"n_estimators": [65, 110, 170], "max_depth": [10, 17, 25, None],
                      "min_samples_split": [4, 12, 26], "min_samples_leaf": [2, 7, 15],
                      "max_features": [.55, .8, 1.]},
    "XGBoost": {"n_estimators": [170, 310, 520], "max_depth": [3, 5, 7, 9],
                "learning_rate": [.035, .065, .10, .15], "subsample": [.75, .9, 1.],
                "colsample_bytree": [.7, .9, 1.], "min_child_weight": [3, 9, 24],
                "reg_alpha": [0., .15, 1.], "reg_lambda": [1., 4., 12.]},
    "Histogram Gradient Boosting": {"learning_rate": [.045, .075, .12],
                                    "max_iter": [160, 250, 360], "max_leaf_nodes": [15, 31, 63],
                                    "min_samples_leaf": [15, 35, 70], "l2_regularization": [0., .5, 4.]},
    "KNN": {"n_neighbors": [7, 13, 25, 45], "weights": ["uniform", "distance"], "p": [1, 2]},
    "Logistic Regression": {"C": [.001, .003, .01, .03, .1, .3, 1, 3, 10, 30]},
    "Linear SVM": {"C": [.0001, .0003, .001, .003, .01, .03, .1, .3, 1., 3.]},
    "Linear SVR": {"regressor__C": [.0001, .001, .01, .1, 1.],
                   "regressor__epsilon": [.015, .04, .08]},
    "Ridge": {"alpha": [.001, .01, .1, 1, 5, 10, 25, 60, 100, 250]},
    "Lasso": {"regressor__alpha": [.00001, .00003, .0001, .0002, .0005, .001, .002, .004, .01, .02]},
    "Elastic Net": {"regressor__alpha": [.00003, .0001, .0005, .001, .01],
                    "regressor__l1_ratio": [.1, .35, .65, .9]},
    "AdaBoost": {"n_estimators": [35, 65, 100], "learning_rate": [.09, .17, .3, .7],
                 "estimator__max_depth": [2, 4, 6]},
    "Decision Tree": {"max_depth": [6, 9, 13, 18, 25], "min_samples_leaf": [3, 9, 20, 50]},
    "Gaussian Naive Bayes": {"var_smoothing": np.geomspace(1e-12, 1e-2, 12).tolist()},
}
LINEAR = {"Simple Linear", "Multiple Linear", "Polynomial", "Ridge", "Lasso", "Elastic Net",
          "Linear SVR", "Logistic Regression", "Linear SVM"}
LINEAR_R2 = {"Simple Linear", "Multiple Linear", "Polynomial"}
BOOSTING = {"XGBoost", "Histogram Gradient Boosting"}


def default_spec(name, method):
    spec = {"model": name, "imputation": method, "scaling": "standard"
            if name in LINEAR or name == "KNN" else "none", "configuration": "original",
            "selection": "none", "amount": None, "neighbors": 5, "params": {}}
    if name == "Simple Linear":
        spec.update(selection="kbest", amount=1)
    elif name == "Polynomial":
        spec.update(selection="polynomial", amount=6)
    return spec


def build_pipeline(spec, task, config):
    estimator = model_library(task, config["workers"])[spec["model"]]
    estimator.set_params(**spec["params"])
    return make_pipeline(estimator, task, spec["imputation"], spec["scaling"],
                         spec["configuration"], spec["selection"], spec["amount"],
                         spec["neighbors"], config["reference_size"])


def folds_for(frame, count, grouped):
    labels = categories(frame["rank"])
    if grouped:
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=SEED)
        splits = list(splitter.split(frame, labels, groups=frame["_group"]))
        for train, val in splits:
            assert not np.intersect1d(frame["_group"].iloc[train], frame["_group"].iloc[val]).size
        return splits
    return list(StratifiedKFold(n_splits=count, shuffle=True, random_state=SEED).split(frame, labels))


def feature_names(pipeline, X):
    names = pipeline.named_steps["features"].transform(X.iloc[:1]).columns.to_numpy()
    selector = pipeline.named_steps.get("select")
    if selector is not None:
        if hasattr(selector, "get_support"):
            names = names[selector.get_support()]
        else:
            names = selector.get_feature_names_out()
    if "polynomial" in pipeline.named_steps:
        names = pipeline.named_steps["polynomial"].get_feature_names_out(names)
    return names


def predict_batches(pipeline, X, method="predict"):
    # Keep peak pairwise distances bounded for KNN and reuse this in the CLI.
    size = 1500 if isinstance(pipeline.named_steps["model"],
                              (KNeighborsClassifier, KNeighborsRegressor)) else len(X)
    predict = getattr(pipeline, method)
    return np.concatenate([predict(X.iloc[index:index + size]) for index in range(0, len(X), size)])


def score_values(task, y, prediction, pipeline, X, spec):
    if task == "regression":
        predictors = len(feature_names(pipeline, X)) if spec["model"] in LINEAR_R2 else None
        return regression_metrics(y, prediction, predictors)
    proba = predict_batches(pipeline, X, "predict_proba") if hasattr(pipeline, "predict_proba") else None
    return classification_metrics(y, prediction, proba)


def target(frame, task):
    return frame["rank"].to_numpy() if task == "regression" else categories(frame["rank"])


def primary(task):
    return "r2" if task == "regression" else "accuracy"


def compare(stage, task, specs, frame, cv, config, paths):
    """Evaluate specifications on identical folds and persist each completed result."""
    tables, plots, checkpoints = paths
    y = target(frame, task)
    X = frame[FEATURES]
    rows = []
    for spec in specs:
        token = sha256(json.dumps([stage, task, spec, len(frame), len(cv)],
                                  sort_keys=True).encode()).hexdigest()[:16]
        checkpoint = checkpoints / f"{stage}_{task}_{token}.json"
        if checkpoint.exists():
            rows.append(json.loads(checkpoint.read_text()))
            continue
        print(f"{config['mode']} {task} {stage}: {spec['model']} / {spec['imputation']} / "
              f"{spec['configuration']} / {spec['selection']} {spec['amount'] or ''}", flush=True)
        fold_results, fit_times, prediction_times, train_scores = [], [], [], []
        held_predictions = np.empty(len(y))
        fold_feature_names = []
        for train, val in cv:
            pipeline = build_pipeline(spec, task, config)
            start = perf_counter()
            pipeline.fit(X.iloc[train], y[train])
            fit_times.append(perf_counter() - start)
            start = perf_counter()
            prediction = predict_batches(pipeline, X.iloc[val])
            prediction_times.append(perf_counter() - start)
            held_predictions[val] = prediction
            fold_results.append(score_values(task, y[val], prediction, pipeline, X.iloc[val], spec))
            train_subset = np.random.default_rng(SEED).choice(train, min(2000, len(train)), replace=False)
            score = r2_score if task == "regression" else accuracy_score
            train_scores.append(score(y[train_subset], predict_batches(pipeline, X.iloc[train_subset])))
            names = feature_names(pipeline, X.iloc[train])
            fold_feature_names.append(names.tolist())
        # Keep hyperparameters explicit, including defaults set in model_library.
        base_parameters = pipeline.named_steps["model"].get_params()
        parameters = {name: value for name, value in base_parameters.items()
                      if value is not None and isinstance(value, (int, float, bool, str))
                      and not (isinstance(value, float) and not np.isfinite(value))}
        parameters.update(spec["params"])
        metrics = pd.DataFrame(fold_results).astype(float)
        row = {**spec, "parameters": parameters, "task": task, "folds": len(cv),
               "cv_rows": len(frame), "train_rows_per_fold_min": min(len(train) for train, _ in cv),
               "train_rows_per_fold_max": max(len(train) for train, _ in cv),
               "fold_validation_scores": metrics[primary(task)].tolist(),
               "cv_mean": float(metrics[primary(task)].mean()),
               "cv_std": float(metrics[primary(task)].std(ddof=0)),
               "training_score_sample_mean": float(np.mean(train_scores)),
               "train_score_sample_rows_per_fold": min(2000, min(len(train) for train, _ in cv)),
               "fit_seconds_mean": float(np.mean(fit_times)),
               "prediction_seconds_mean": float(np.mean(prediction_times)),
               "feature_count_mean": float(np.mean([len(names) for names in fold_feature_names])),
               "features_by_fold": fold_feature_names}
        row.update({f"cv_{name}": float(value) if np.isfinite(value) else None
                    for name, value in metrics.mean().items()})
        if stage == "algorithms" and task == "classification":
            key = re.sub(r"[^a-z0-9]+", "_", spec["model"].lower()).strip("_")
            confusion_outputs(y, held_predictions.astype(int), tables,
                              plots if key == "xgboost" else None, f"cv_{key}")
        write_json(checkpoint, row)
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("cv_mean", ascending=False)
    result.to_csv(tables / f"{stage}_{task}.csv", index=False)
    return result


def specification(row):
    result = {key: row[key] for key in ["model", "imputation", "scaling", "configuration",
                                        "selection", "amount", "neighbors", "params"]}
    amount = result["amount"]
    if pd.isna(amount):
        result["amount"] = None
    elif isinstance(amount, np.generic):
        result["amount"] = amount.item()
    result["neighbors"] = int(result["neighbors"])
    return result


def tune(spec, task, frame, folds, config, paths):
    tables, _, checkpoints = paths
    model = spec["model"]
    name = model.lower().replace(" ", "_")
    key = checkpoints / f"search_{task}_{name}.json"
    if key.exists():
        return json.loads(key.read_text())
    print(f"{config['mode']} {task} randomized search: {model}", flush=True)
    distributions = {f"model__{key}": values for key, values in SEARCH[model].items()}
    search = RandomizedSearchCV(build_pipeline(spec, task, config), distributions,
                                n_iter=config["tuning_iterations"], cv=folds, n_jobs=1,
                                scoring=primary(task), random_state=SEED, refit=False, error_score="raise")
    search.fit(frame[FEATURES], target(frame, task))
    pd.DataFrame(search.cv_results_).to_csv(tables / f"search_{task}_{name}.csv", index=False)
    best = search.cv_results_["params"][search.best_index_]
    tuned = {**spec, "params": {key.removeprefix("model__"): value for key, value in best.items()}}
    write_json(key, tuned)
    return tuned


def run_task(train, task, grouped, config, paths):
    tables, _, _ = paths

    def sample(size):
        return train.sample(min(size, len(train)), random_state=SEED)

    def evaluate(stage, specs, size, fold_count=3):
        frame = sample(size)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Features .* are constant.", category=UserWarning)
            warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
            return compare(stage, task, specs, frame, folds_for(frame, fold_count, grouped), config, paths)

    linear = "Ridge" if task == "regression" else "Logistic Regression"
    imputation_specs = []
    for name in [linear, "Histogram Gradient Boosting"]:
        for method in ["D1", "D2", "D3", "D4", "D5"]:
            neighbors = [3, 5, 7] if method == "D4" else [5]
            imputation_specs.extend({**default_spec(name, method), "neighbors": count} for count in neighbors)
        imputation_specs.append({**default_spec(name, "D5"), "configuration": "indicators"})
    experiment = evaluate("imputation", imputation_specs, config["imputation_rows"])
    by_method = experiment.loc[experiment.configuration.eq("original")].copy()
    # Average score ranks across the two model families. Break ties with fold stability and fit time.
    by_method["score_rank"] = by_method.groupby("model")["cv_mean"].rank(ascending=False)
    ranking = (by_method.sort_values(["score_rank", "cv_std", "fit_seconds_mean"])
               .drop_duplicates(["model", "imputation"]).groupby("imputation").agg(
                   average_score_rank=("score_rank", "mean"), mean_cv_std=("cv_std", "mean"),
                   mean_fit_seconds=("fit_seconds_mean", "mean"))
               .sort_values(["average_score_rank", "mean_cv_std", "mean_fit_seconds"]))
    ranking["shortlisted"] = np.arange(len(ranking)) < 2
    ranking.to_csv(tables / f"imputation_shortlist_{task}.csv")
    base_method, alternate = ranking.index[:2]
    specs = [default_spec(name, base_method) for name in model_library(task, config["workers"])]
    best_neighbors = int(experiment.loc[experiment.imputation.eq("D4"), "neighbors"].iloc[0])
    for spec in specs:
        if base_method == "D4":
            spec["neighbors"] = best_neighbors
    broad = evaluate("algorithms", specs, config["comparison_rows"])
    # Scaling compares the same models, examples and folds across transformations.
    scale_models = ["KNN", "Ridge", "Linear SVR"] if task == "regression" else [
        "KNN", "Logistic Regression", "Linear SVM"]
    scale_specs = [{**default_spec(name, base_method), "scaling": scaling,
                    "neighbors": best_neighbors if base_method == "D4" else 5}
                   for name in scale_models for scaling in ["none", "minmax", "standard"]]
    evaluate("scaling", scale_specs, config["selection_rows"])

    leaders = broad.loc[~broad["model"].isin(["Dummy", "Simple Linear", "Multiple Linear", "Polynomial"])].head(3)
    engineer_specs = []
    for _, row in leaders.iterrows():
        original = specification(row)
        for variant in ["original", "engineered", "indicators", "engineered_indicators", "engineered_log"]:
            engineer_specs.append({**original, "configuration": variant})
        engineer_specs.append({**original, "imputation": alternate,
                               "neighbors": best_neighbors if alternate == "D4" else 5})
        if original["model"] in BOOSTING:
            engineer_specs += [{**original, "imputation": "native", "configuration": variant}
                               for variant in ["original", "engineered"]]
    engineering = evaluate("engineering", engineer_specs, config["engineering_rows"])
    original = specification(engineering.iloc[0])
    # Selection requires complete inputs. Compare every transform with its matched control.
    if original["imputation"] == "native":
        original["imputation"] = base_method
        original["neighbors"] = best_neighbors if base_method == "D4" else 5
    original.update(configuration="original", selection="none", amount=None)
    selection_specs = [original]
    for method, amounts in [("correlation", [.85, .90, .95]), ("kbest", [10, 15, 20, "all"]),
                            ("rfe", [15]), ("forest", [15]), ("pca", [.90, .95, .99])]:
        for amount in amounts:
            scaling = "standard" if method in {"pca", "rfe"} else original["scaling"]
            selection_specs.append({**original, "selection": method, "amount": amount, "scaling": scaling})
    selection = evaluate("selection", selection_specs, config["selection_rows"])
    selection["delta_vs_original"] = selection.cv_mean - selection.loc[selection.selection.eq("none"), "cv_mean"].iloc[0]
    selection.to_csv(tables / f"selection_{task}.csv", index=False)

    # Compare tuned and untuned versions on identical five-fold confirmation data in FULL.
    tuning_specs = []
    tuning_frame = sample(config["tuning_rows"])
    tuning_folds = folds_for(tuning_frame, 3, grouped)
    for name in leaders["model"]:
        spec = specification(engineering.loc[engineering["model"].eq(name)].iloc[0])
        tuning_specs.append(spec)
        tuning_specs.append(tune(spec, task, tuning_frame, tuning_folds, config, paths))
    chosen_selection = specification(selection.iloc[0])
    if chosen_selection["selection"] != "none":
        tuning_specs.append(chosen_selection)
    # Confirmation samples are disjoint from the tuning sample. All remain in outer training.
    confirmation_pool = train.drop(index=tuning_frame.index)
    confirmation = confirmation_pool.sample(min(config["confirmation_rows"], len(confirmation_pool)),
                                            random_state=SEED + 1)
    confirmation = confirmation.loc[~confirmation["_group"].isin(tuning_frame["_group"])]
    result = compare("confirmation", task, tuning_specs, confirmation,
                     folds_for(confirmation, 5 if config["mode"] == "full" else 3, grouped), config, paths)

    if not config["scaleup_rows"]:
        return specification(result.iloc[0])
    # Larger training-only validation estimates the effect of model capacity and row count.
    # Only two grouped folds are used here to keep this incremental check tractable.
    top_specs = [specification(row) for _, row in result.drop_duplicates("model").head(2).iterrows()]
    # Validate the fixed-iteration refit configuration. With no internal early-stop
    # split, the final HGB estimator can use every row for boosting updates.
    for spec in top_specs:
        if spec["model"] == "Histogram Gradient Boosting":
            spec["params"]["early_stopping"] = False
    variants = top_specs.copy()
    for spec in top_specs:
        if spec["model"] == "XGBoost":
            variants.append({**spec, "params": {**spec["params"], "n_estimators": 730,
                                               "learning_rate": .055, "max_depth": 7}})
        if spec["model"] == "Histogram Gradient Boosting":
            variants.append({**spec, "params": {**spec["params"], "max_iter": 450,
                                               "learning_rate": .07, "max_leaf_nodes": 63}})
    result = evaluate("scaleup", variants, config["scaleup_rows"], 2)
    return specification(result.iloc[0])


def save_model(path, pipeline):
    temporary = path.with_suffix(".tmp")
    joblib.dump(pipeline, temporary, compress=3)
    temporary.replace(path)


def fit_final(train, test, specs, config, tables, plots):
    mode = config["mode"]
    model_dir = ROOT / "models" / mode
    model_dir.mkdir(parents=True, exist_ok=True)
    marker = tables / "final_metrics.json"
    if marker.exists() and all((model_dir / f"{task}.joblib").exists() for task in specs):
        return json.loads(marker.read_text())
    summary, predictions = {}, {}
    for task, spec in specs.items():
        print(f"{mode} locked final fit: {task} / {spec['model']}", flush=True)
        fit_rows = train if config["final_train_limit"] is None else train.sample(
            min(config["final_train_limit"], len(train)), random_state=SEED)
        X = fit_rows[FEATURES]
        y = target(fit_rows, task)
        pipeline = build_pipeline(spec, task, config)
        start = perf_counter()
        pipeline.fit(X, y)
        fit_seconds = perf_counter() - start
        save_model(model_dir / f"{task}.joblib", pipeline)
        print(f"{mode} locked final holdout evaluation: {task}", flush=True)
        X_test = test[FEATURES]
        y_test = target(test, task)
        start = perf_counter()
        predicted = predict_batches(pipeline, X_test)
        prediction_seconds = perf_counter() - start
        metrics = score_values(task, y_test, predicted, pipeline, X_test, spec)
        rows = np.random.default_rng(SEED).choice(len(X), min(10000, len(X)), replace=False)
        scoring = r2_score if task == "regression" else accuracy_score
        fit_score = scoring(y[rows], predict_batches(pipeline, X.iloc[rows]))
        names = feature_names(pipeline, X)
        summary[task] = {"spec": spec, "train_rows": len(X), "test_rows": len(test),
                         "fit_seconds": fit_seconds, "prediction_seconds": prediction_seconds,
                         "training_score_sample": fit_score, "training_score_sample_rows": len(rows),
                         "features": names.tolist(), **metrics}
        predictions[task] = predicted
        loaded = joblib.load(model_dir / f"{task}.joblib")
        np.testing.assert_allclose(loaded.predict(X_test.iloc[:30]), predicted[:30], rtol=1e-6, atol=.03)
        if task == "classification":
            confusion_outputs(y_test, predicted, tables, plots, "final")
            probability = predict_batches(pipeline, X_test, "predict_proba") if hasattr(pipeline, "predict_proba") else None
    ranks, classes = predictions["regression"], predictions["classification"]
    evaluation_label = "Independent test" if mode == "full" else "QUICK development holdout"
    final_plots(test["rank"].to_numpy(), ranks, categories(test["rank"]), probability, plots,
                evaluation_label)
    examples = pd.DataFrame({"id": test.id.to_numpy(), "actual_rank": test["rank"].to_numpy(),
                             "predicted_rank": ranks, "absolute_rank_error": np.abs(test["rank"].to_numpy() - ranks),
                             "predicted_profitability_category": np.asarray(CLASSES)[classes]})
    examples.sample(min(12, len(examples)), random_state=SEED).to_csv(tables / "example_predictions.csv", index=False)
    write_json(marker, summary)
    return summary
