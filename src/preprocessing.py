"""Fold-fitted preprocessing shared by all supervised pipelines."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif, f_regression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler

from src.data_utils import FEATURES, SEED

RATIOS = {
    "revolving_to_lending_ratio": ("f1", "f17"),
    "airline_spending_ratio": ("f6", "f5"), "other_spending_ratio": ("f7", "f5"),
    "entertainment_spending_ratio": ("f8", "f5"), "lodging_spending_ratio": ("f9", "f5"),
    "dining_spending_ratio": ("f10", "f5"), "spending_per_active_card": ("f5", "f20"),
    "redeemed_to_reward_balance_ratio": ("f21", "f4"),
    "email_click_to_open_ratio": ("f23", "f22"),
    "collection_to_cancellation_ratio": ("f3", "f2"),
    "consumer_lending_ratio": ("f18", "f17"),
    "supplementary_accounts_per_card": ("f19", "f20"),
    "logins_per_active_card": ("f12", "f20"),
}
COUNTS = {"f2", "f3", "f12", "f13", "f15", "f19", "f20", "f22", "f23"}
IMPUTATIONS = {"D1": "mean", "D2": "median", "D3": "most_frequent"}


class FeatureBuilder(TransformerMixin, BaseEstimator):
    def __init__(self, configuration="original"):
        self.configuration = configuration

    def fit(self, X, y=None):
        raw = X[FEATURES]
        self.log_columns_ = raw.columns[raw.skew().abs().gt(2)].tolist()
        self.signed_columns_ = set(raw.columns[raw.min().lt(0)])
        return self

    def transform(self, X):
        raw = X[FEATURES]
        extra = {}
        if self.configuration in {"engineered", "engineered_log", "engineered_indicators"}:
            for name, (numerator, denominator) in RATIOS.items():
                extra[name] = raw[numerator].div(raw[denominator].replace(0, np.nan))
            extra["total_categorized_spending"] = raw[["f6", "f7", "f8", "f9", "f10"]].sum(
                axis=1, min_count=5)
            extra["spending_difference"] = raw.f5 - extra["total_categorized_spending"]
        if self.configuration in {"indicators", "engineered_indicators"}:
            extra.update({f"{name}_missing": raw[name].isna().astype("float32") for name in FEATURES})
        if self.configuration == "engineered_log":
            for name in self.log_columns_:
                values = raw[name]
                if name in self.signed_columns_:
                    extra[f"{name}_signed_log"] = np.sign(values) * np.log1p(np.abs(values))
                else:
                    extra[f"{name}_log"] = np.log1p(values.where(values.ge(0)))
        if not extra:
            return raw
        return pd.concat([raw, pd.DataFrame(extra, index=raw.index)], axis=1).replace(
            [np.inf, -np.inf], np.nan)


class NumericImputer(TransformerMixin, BaseEstimator):
    def __init__(self, method="D2", neighbors=5, reference_size=2000, batch_size=1024):
        self.method = method
        self.neighbors = neighbors
        self.reference_size = reference_size
        self.batch_size = batch_size

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        self.strategies_ = {}
        self.reference_rows_ = 0
        self.empty_columns_ = X.columns[X.isna().all()].tolist()
        if self.method == "D4":
            sample = X.sample(min(self.reference_size, len(X)), random_state=SEED).copy()
            # Ensure a rare observed variable has a donor if the random draw missed it.
            for name in sample.columns[sample.isna().all()]:
                if name not in self.empty_columns_:
                    donor = X.loc[[X[name].first_valid_index()]]
                    sample = pd.concat([sample, donor])
            sample = self.fill_empty(sample)
            self.scaler_ = StandardScaler().fit(sample)
            self.reference_rows_ = len(sample)
            self.imputer_ = KNNImputer(n_neighbors=min(self.neighbors, len(sample)),
                                       keep_empty_features=True).fit(self.scaler_.transform(sample))
            return self
        if self.method == "D5":
            skew = X.skew().abs()
            q1, q3 = X.quantile(.25), X.quantile(.75)
            iqr = q3 - q1
            outside = (X.lt(q1 - 1.5 * iqr) | X.gt(q3 + 1.5 * iqr)).sum()
            outlier_rate = outside.div(X.count().replace(0, np.nan))
            modal_share = X.apply(lambda col: col.value_counts(normalize=True).max())
            missing_rate = X.isna().mean()
            for name in self.columns_:
                strategy = "median"
                if name in self.empty_columns_:
                    strategy = "constant"
                elif name.endswith("_missing") or name in COUNTS and modal_share[name] >= .20:
                    strategy = "most_frequent"
                elif skew[name] <= 1 and outlier_rate[name] <= .05 and missing_rate[name] <= .30:
                    strategy = "mean"
                self.strategies_[name] = strategy
            groups = []
            for strategy in ["mean", "median", "most_frequent", "constant"]:
                names = [name for name in self.columns_ if self.strategies_[name] == strategy]
                if names:
                    groups.append((strategy, SimpleImputer(strategy=strategy, fill_value=0
                                   if strategy == "constant" else None, keep_empty_features=True), names))
            self.imputer_ = ColumnTransformer(groups, verbose_feature_names_out=False).set_output(
                transform="pandas").fit(X)
        else:
            strategy = IMPUTATIONS[self.method]
            self.strategies_ = {name: "constant" if name in self.empty_columns_ else strategy
                                for name in self.columns_}
            self.imputer_ = SimpleImputer(strategy=strategy, keep_empty_features=True).fit(
                self.fill_empty(X))
        return self

    def fill_empty(self, X):
        if not self.empty_columns_:
            return X
        return X.assign(**{name: X[name].fillna(0) for name in self.empty_columns_})

    def transform(self, X):
        if self.method == "D4":
            if not X.isna().to_numpy().any():
                return X.to_numpy()
            batches = []
            for start in range(0, len(X), self.batch_size):
                batch = self.fill_empty(X.iloc[start:start + self.batch_size])
                scaled = self.scaler_.transform(batch)
                values = self.scaler_.inverse_transform(self.imputer_.transform(scaled))
                batches.append(np.where(batch.notna(), batch, values))
            return np.concatenate(batches)
        values = self.imputer_.transform(self.fill_empty(X))
        if self.method == "D5":
            return values[self.columns_].to_numpy()
        return values

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class CorrelationFilter(TransformerMixin, BaseEstimator):
    def __init__(self, threshold=.90):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = pd.DataFrame(X).corr().abs().to_numpy()
        keep = []
        for col in range(X.shape[1]):
            if not np.any(corr[col, keep] > self.threshold):
                keep.append(col)
        self.support_ = np.isin(np.arange(X.shape[1]), keep)
        return self

    def get_support(self):
        return self.support_

    def transform(self, X):
        return X[:, self.support_]


def make_pipeline(model, task, method="D2", scaling="none", configuration="original",
                  selection="none", amount=None, neighbors=5, reference_size=2000):
    score = f_regression if task == "regression" else f_classif
    steps = [("features", FeatureBuilder(configuration))]
    if method != "native":
        steps.append(("impute", NumericImputer(method, neighbors, reference_size)))
    if scaling == "standard" or selection in {"pca", "rfe", "polynomial"}:
        steps.append(("scale", StandardScaler()))
    elif scaling == "minmax":
        steps.append(("scale", MinMaxScaler()))
    if selection in {"kbest", "polynomial"}:
        steps.append(("select", SelectKBest(score, k=amount)))
        if selection == "polynomial":
            steps.append(("polynomial", PolynomialFeatures(2, include_bias=False)))
    elif selection == "correlation":
        steps.append(("select", CorrelationFilter(amount)))
    elif selection == "rfe":
        estimator = Ridge() if task == "regression" else LogisticRegression(max_iter=250)
        steps.append(("select", RFE(estimator, n_features_to_select=amount, step=.25)))
    elif selection == "forest":
        tree = RandomForestRegressor if task == "regression" else RandomForestClassifier
        estimator = tree(n_estimators=36, max_depth=9, random_state=SEED, n_jobs=1)
        steps.append(("select", SelectFromModel(estimator, max_features=amount, threshold=-np.inf)))
    elif selection == "pca":
        steps.append(("select", PCA(n_components=amount, svd_solver="full")))
    steps.append(("model", model))
    return Pipeline(steps)
