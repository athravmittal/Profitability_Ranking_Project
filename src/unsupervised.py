"""Behavioural clustering and association-rule demonstrations on training records."""
from itertools import combinations
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.data_utils import FEATURES, SEED, categories
from src.evaluation import BLUE, save_plot
from src.preprocessing import NumericImputer


def clustering(train, config, tables, plots):
    full = config["mode"] == "full"
    data = train.sample(min(len(train), 14000 if full else 4000), random_state=SEED)
    features = data[FEATURES]
    imputed = NumericImputer("D2").fit_transform(features)
    standardized = StandardScaler().fit_transform(imputed)
    pca = PCA(n_components=2, random_state=SEED).fit_transform(standardized)
    small = np.random.default_rng(SEED).choice(len(data), min(3000 if full else 2000, len(data)),
                                             replace=False)
    rows, profiles = [], []

    def evaluate(name, parameters, matrix, labels, records, elapsed, inertia=None):
        valid = labels >= 0
        groups = np.unique(labels[valid])
        n_groups = len(groups)
        sample = np.flatnonzero(valid)
        sample = np.random.default_rng(SEED).choice(sample, min(1400, len(sample)), replace=False)
        silhouette = (silhouette_score(matrix[sample], labels[sample])
                      if 1 < len(np.unique(labels[sample])) < len(sample) else None)
        db = (davies_bouldin_score(matrix[valid], labels[valid])
              if 1 < n_groups < valid.sum() else None)
        rows.append({"method": name, "configuration": parameters, "rows": len(labels),
                     "clusters": n_groups, "noise_points": int((~valid).sum()),
                     "noise_pct": (~valid).mean() * 100, "inertia": inertia, "silhouette": silhouette,
                     "silhouette_rows": len(sample), "davies_bouldin": db, "fit_seconds": elapsed})
        grouped = records.assign(cluster=labels).groupby("cluster")
        profile = grouped[FEATURES].mean().add_prefix("mean_observed_")
        profile["count"] = grouped.size()
        profile["observed_rank_median"] = grouped["rank"].median()
        profile["observed_rank_mean"] = grouped["rank"].mean()
        profile["method"], profile["configuration"] = name, parameters
        profiles.append(profile.reset_index())

    kmeans_labels = {}
    for k in range(2, 11):
        start = perf_counter()
        model = KMeans(n_clusters=k, n_init=6, random_state=SEED).fit(standardized)
        evaluate("K-Means", f"k={k}", standardized, model.labels_, data,
                 perf_counter() - start, model.inertia_)
        kmeans_labels[k] = model.labels_
    k_rows = pd.DataFrame(rows)
    best_k = int(k_rows.loc[k_rows.silhouette.idxmax(), "configuration"].split("=")[1])

    subset = standardized[small]
    records = data.iloc[small]
    start = perf_counter()
    agglom = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(subset)
    evaluate("Agglomerative", f"ward, k={best_k}", subset, agglom, records, perf_counter() - start)
    hierarchy = linkage(subset, method="ward")
    plt.figure(figsize=(11, 5))
    dendrogram(hierarchy, truncate_mode="lastp", p=28, leaf_rotation=45)
    plt.ylabel("Ward linkage distance")
    plt.title("Behavioural hierarchy (truncated)")
    save_plot(plots, "clustering_dendrogram")

    db_labels = []
    plt.figure(figsize=(8, 4))
    for minimum in [5, 12]:
        neighbors = NearestNeighbors(n_neighbors=minimum).fit(subset)
        ordered = np.sort(neighbors.kneighbors(subset)[0][:, -1])
        plt.plot(ordered, label=f"min_samples={minimum}")
        for percentile in [.80, .90, .96]:
            eps = max(float(np.quantile(ordered, percentile)), 1e-9)
            start = perf_counter()
            labels = DBSCAN(eps=eps, min_samples=minimum).fit_predict(subset)
            evaluate("DBSCAN", f"eps={eps:.5f}, min_samples={minimum}", subset, labels, records,
                     perf_counter() - start)
            db_labels.append(labels)
    plt.legend()
    plt.xlabel("Records sorted by neighbour distance")
    plt.ylabel("Standardized Euclidean distance")
    save_plot(plots, "clustering_k_distances")

    db_metrics = pd.DataFrame(rows[-len(db_labels):])
    best_db = int(db_metrics.silhouette.fillna(-1).idxmax())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    displays = [("K-Means", pca, kmeans_labels[best_k]), ("Agglomerative", pca[small], agglom),
                ("DBSCAN", pca[small], db_labels[best_db])]
    for ax, (name, points, labels) in zip(axes, displays):
        palette = plt.get_cmap("tab10")
        colors = ["#b8bcc0" if label < 0 else palette(int(label) % 10) for label in labels]
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=6, alpha=.45)
        ax.set(title=name, xlabel="PC 1", ylabel="PC 2")
    fig.suptitle("Behavioural clusters projected onto two principal components")
    save_plot(plots, "clustering_pca")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["inertia", "silhouette"]):
        ax.plot(range(2, 11), k_rows[metric], marker="o", color=BLUE)
        ax.set(xlabel="Number of clusters", ylabel=metric.replace("_", " ").title())
    save_plot(plots, "clustering_kmeans_selection")
    pd.DataFrame(rows).to_csv(tables / "clustering_results.csv", index=False)
    pd.concat(profiles).to_csv(tables / "clustering_profiles.csv", index=False)
    labels = kmeans_labels[best_k]
    observed = pd.crosstab(pd.Series(labels, name="cluster"), categories(data["rank"]))
    observed.to_csv(tables / "clustering_observed_rank_bins.csv")


def association(train, config, tables, plots):
    high_items = {"f5": "High total spending", "f1": "High revolving balance", "f11": "High risk score",
                  "f4": "High rewards balance", "f12": "Frequent website logins",
                  "f22": "Frequent email opens", "f6": "High airline spending", "f17": "High lending limit"}
    positive_items = {"f13": "Lounge access present", "f2": "Cancellation activity present"}
    quartile = train[list(high_items)].quantile(.75)
    data = train.sample(min(75000 if config["mode"] == "full" else 11000, len(train)), random_state=SEED)
    transactions = pd.DataFrame(
        {label: data[col].gt(quartile[col]) for col, label in high_items.items()}
        | {label: data[col].gt(0) for col, label in positive_items.items()})
    pd.DataFrame([{"feature": col, "item": label, "strictly_greater_than": quartile[col]}
                  for col, label in high_items.items()] +
                 [{"feature": col, "item": label, "strictly_greater_than": 0}
                  for col, label in positive_items.items()]).to_csv(tables / "association_thresholds.csv", index=False)
    support, confidence = .025, .25
    toy = transactions.iloc[:1500, :6]
    naive = []
    for length in [1, 2, 3]:
        for members in combinations(toy.columns, length):
            frequency = toy[list(members)].all(axis=1).mean()
            if frequency >= support:
                naive.append({"items": " + ".join(members), "support": frequency})
    pd.DataFrame(naive).to_csv(tables / "association_naive.csv", index=False)
    toy_apriori = apriori(toy, min_support=support, max_len=3, use_colnames=True)
    assert len(naive) == len(toy_apriori)
    itemsets = apriori(transactions, min_support=support, max_len=3, use_colnames=True)
    rules = association_rules(itemsets, num_itemsets=len(transactions), metric="confidence",
                              min_threshold=confidence).sort_values(["lift", "support"], ascending=False)
    for column in ["antecedents", "consequents"]:
        rules[column] = rules[column].map(lambda values: " + ".join(sorted(values)))
    itemsets["itemsets"] = itemsets.itemsets.map(lambda values: " + ".join(sorted(values)))
    itemsets.sort_values("support", ascending=False).to_csv(tables / "association_itemsets.csv", index=False)
    rules.to_csv(tables / "association_rules.csv", index=False)
    if len(rules):
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=rules, x="support", y="confidence", hue="lift", size="lift",
                        palette="viridis", sizes=(24, 165))
        plt.title("Apriori rules on training transactions")
        save_plot(plots, "association_rule_metrics")
