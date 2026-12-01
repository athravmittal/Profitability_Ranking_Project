"""Local data ingestion, integrity checks, and reproducible partitions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Company_Profit_Ranking.xlsx"
CACHE = ROOT / "data" / "processed" / "records.parquet"
AUDIT = CACHE.with_suffix(".json")
SEED = 42
RANK_MIN, RANK_MAX = 1, 500_000
FEATURES = [f"f{i}" for i in range(1, 24)]
CLASSES = ["Very High", "High", "Medium", "Low", "Very Low"]
CLASS_ENDS = [100_000, 200_000, 300_000, 400_000, 500_000]
DESCRIPTIONS = [
    "Average Revolve Balance in last 12 months", "Cancellation Calls in last 12 months",
    "Cancellation Calls due to Collection", "Rewards Points Balance",
    "Total Spend in last 12 months", "Airlines Spend in 12 months", "Other Spend in 12 months",
    "Entertainment Spend in 12 months", "Lodging Spend in 12 months", "Dining Spend in 12 months",
    "Average Risk Score in 12 months", "Login Counts to website", "Lounge Access Count",
    "Credits used in airlines", "Cab benefits usage", "Entertainment Credit Used Amount",
    "Total Lend Line Amount", "Total Consumer Lend Line Amount", "Number of Supplementary Accounts",
    "Count of Active Charge Cards", "Rewards points redeemed in 12 months",
    "Emails opened in last 6 months", "Emails clicked in last 6 months",
]


def categories(rank):
    return np.searchsorted(CLASS_ENDS, np.asarray(rank), side="left")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def clean_headers(frame):
    frame.columns = frame.columns.astype(str).str.strip()
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names after trimming whitespace.")
    missing = sorted(set(FEATURES).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    return frame


def numeric_features(frame):
    raw = frame[FEATURES]
    numeric = raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    invalid = (raw.notna() & numeric.isna()).sum().astype(int)
    return numeric.astype("float64"), invalid


def link_groups(ids, vectors):
    """Connect rows sharing an ID or an exactly equal feature vector."""
    rows = np.arange(len(ids))
    first_id = ids.groupby(ids, sort=False).transform("idxmin").to_numpy()
    first_vector = pd.Series(rows).groupby(vectors, sort=False).transform("min").to_numpy()
    links = coo_matrix((np.ones(2 * len(rows), dtype=np.int8),
                        (np.tile(rows, 2), np.r_[first_id, first_vector])),
                       shape=(len(rows), len(rows)))
    return connected_components(links, directed=False, return_labels=True)[1]


def ingest(source=None):
    """Read the complete Excel sheet once, or reuse the atomically written cache."""
    path = Path(source).expanduser().resolve() if source else RAW
    source_key = source_digest(path) if path.is_file() else None
    if CACHE.exists() and AUDIT.exists():
        audit = json.loads(AUDIT.read_text())
        if (source_key is None and source is None) or audit["source_sha256"] == source_key:
            return pd.read_parquet(CACHE), audit
        raise ValueError("Cached source differs. Use a fresh project data/processed directory for a different workbook.")
    if not path.is_file():
        raise FileNotFoundError(f"Use --xlsx to provide the workbook or copy it to {RAW}")
    raw = clean_headers(pd.read_excel(path, engine="calamine", keep_default_na=False,
                                      na_values=[""]))
    expected = ["id", *FEATURES, "rank"]
    if set(raw.columns) != set(expected):
        raise ValueError(f"Expected exactly these columns: {expected}")
    print(f"Loaded source shape: {raw.shape}", flush=True)
    features, invalid = numeric_features(raw)
    ids = pd.to_numeric(raw.id, errors="coerce")
    ranks = pd.to_numeric(raw["rank"], errors="coerce")
    valid_ids = ids.notna() & ids.ge(-(2**63)) & ids.lt(2**63)
    valid_ids &= ids.where(valid_ids).mod(1).eq(0)
    valid_ranks = ranks.between(RANK_MIN, RANK_MAX) & ranks.mod(1).eq(0)
    audit = {
        "source": path.name, "source_sha256": source_key,
        "loaded_rows": len(raw), "columns": len(raw.columns),
        "source_dtypes": raw.dtypes.astype(str).to_dict(),
        "source_memory_mb": raw.memory_usage(deep=True).sum() / 1_000_000,
        "source_missing_values": int(raw[FEATURES].isna().sum().sum()),
        "invalid_feature_cells": invalid.to_dict(),
        "missing_ranks": int(raw["rank"].isna().sum()),
        "invalid_nonmissing_ranks": int((~valid_ranks & raw["rank"].notna()).sum()),
        "invalid_ids": int((~valid_ids).sum()),
        "raw_exact_duplicates": int(raw.duplicated().sum()),
    }
    frame = features.assign(id=ids, rank=ranks).loc[valid_ids & valid_ranks, expected]
    audit["numeric_exact_duplicates_removed"] = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().reset_index(drop=True)
    frame = frame.astype({"id": "int64", "rank": "int32"})
    if frame.empty:
        raise ValueError("No eligible labeled records.")
    # Group using exact numeric equality, including the same pattern of missing cells.
    vectors = frame.groupby(FEATURES, dropna=False, sort=False).ngroup()
    vector_ranks = frame.groupby(vectors)["rank"].nunique()
    components = link_groups(frame.id, vectors)
    bins = categories(frame["rank"])
    grouped = len(np.unique(components)) != len(frame)
    if grouped:
        splitter = GroupShuffleSplit(n_splits=20, test_size=.2, random_state=SEED)
        candidates = splitter.split(frame, bins, groups=components)
        # Pick the grouped split closest to the desired per-category row counts.
        desired = .2 * np.bincount(bins, minlength=5)
        train, test = min(candidates, key=lambda pair: np.abs(
            np.bincount(bins[pair[1]], minlength=5) - desired).sum())
    else:
        train, test = train_test_split(np.arange(len(frame)), test_size=.2,
                                       stratify=bins, random_state=SEED)
    assert not np.intersect1d(train, test).size and len(train) + len(test) == len(frame)
    assert not np.intersect1d(components[train], components[test]).size
    audit.update({
        "eligible_rows": len(frame), "training_rows": len(train), "testing_rows": len(test),
        "rank_min": int(frame["rank"].min()), "rank_max": int(frame["rank"].max()),
        "rank_unique": int(frame["rank"].nunique()),
        "duplicate_rank_rows_beyond_first": int(frame["rank"].duplicated().sum()),
        "rank_positions_absent": RANK_MAX - RANK_MIN + 1 - int(frame["rank"].nunique()),
        "duplicate_id_rows_beyond_first": int(frame.id.duplicated().sum()),
        "duplicate_feature_rows_beyond_first": int(vectors.duplicated().sum()),
        "conflicting_feature_vectors": int(vector_ranks.gt(1).sum()),
        "rows_in_conflicting_vectors": int(vectors.isin(vector_ranks[vector_ranks.gt(1)].index).sum()),
        "grouped_split": bool(grouped),
        "split_category_counts": {name: np.bincount(bins[idx], minlength=5).tolist()
                                  for name, idx in [("train", train), ("test", test)]},
        "missing_feature_cells": int(frame[FEATURES].isna().sum().sum()),
        "rows_with_missing_features": int(frame[FEATURES].isna().any(axis=1).sum()),
        "clean_memory_mb": frame.memory_usage(deep=True).sum() / 1_000_000,
    })
    frame["_group"] = components
    frame["_test"] = False
    frame.loc[test, "_test"] = True
    temporary = CACHE.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(CACHE)
    write_json(AUDIT, audit)
    return frame, audit


def source_digest(path):
    # hashlib.file_digest reads the binary without parsing the workbook.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
