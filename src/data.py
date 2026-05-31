from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd


TRAIN_COLUMNS = ["user_id", "item_id", "is_purchased", "rating", "timestamp", "impressions"]
ITEM_COLUMNS = ["item_id", "category_tags", "series_id", "author_ids"]
LIST_COLUMNS = ["category_tags", "series_id", "author_ids"]


def load_train(path: str | Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    use_cols = list(columns) if columns is not None else TRAIN_COLUMNS
    df = pd.read_parquet(path, columns=use_cols)
    return normalize_train(df)


def train_columns_for_config(cfg: dict) -> List[str]:
    columns = ["user_id", "item_id", "is_purchased", "rating", "timestamp"]
    cand_cfg = cfg.get("candidates", {})
    feat_cfg = cfg.get("features", {})
    need_impressions = (
        int(cand_cfg.get("user_impression_top_k", 0) or 0) > 0
        or bool(feat_cfg.get("use_impression_features", True))
    )
    if need_impressions:
        columns.append("impressions")
    return columns


def load_items(path: str | Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    use_cols = list(columns) if columns is not None else ITEM_COLUMNS
    df = pd.read_parquet(path, columns=use_cols)
    return normalize_items(df)


def load_test_users(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def normalize_train(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["user_id"] = df["user_id"].astype(np.int64)
    df["item_id"] = df["item_id"].astype(np.int64)
    df["is_purchased"] = df["is_purchased"].fillna(False).astype(bool)
    df["rating"] = df["rating"].fillna(0).astype(np.float32)
    return df


def normalize_items(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["item_id"] = df["item_id"].astype(np.int64)
    for col in LIST_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(normalize_list_value)
    return df


def normalize_list_value(value) -> List[int]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return [int(x) for x in value.tolist() if pd.notna(x)]
    if isinstance(value, (list, tuple, set)):
        return [int(x) for x in value if pd.notna(x)]
    if pd.isna(value):
        return []
    return [int(value)]


def list_len(value) -> int:
    return len(normalize_list_value(value))


def explode_list_column(df: pd.DataFrame, id_col: str, list_col: str, value_name: str) -> pd.DataFrame:
    tmp = df[[id_col, list_col]].copy()
    tmp[list_col] = tmp[list_col].map(normalize_list_value)
    tmp = tmp.explode(list_col)
    tmp = tmp[tmp[list_col].notna()]
    tmp = tmp.rename(columns={list_col: value_name})
    if len(tmp):
        tmp[value_name] = tmp[value_name].astype(np.int64)
    return tmp[[id_col, value_name]]


def timestamp_to_numeric(ts: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(ts):
        return ts.astype("int64") / 1e9
    return pd.to_numeric(ts, errors="coerce").astype(float)


def infer_seconds_per_day(ts: pd.Series) -> float:
    values = timestamp_to_numeric(ts)
    span = float(values.max() - values.min()) if len(values) else 0.0
    # Unix timestamps have a span in seconds. Small ordinal timestamps are treated as already day-like.
    return 86400.0 if span > 86400.0 * 30 else 1.0


def recency_decay(ts: pd.Series, ref_ts=None, half_life_days: float = 30.0) -> np.ndarray:
    values = timestamp_to_numeric(ts)
    if ref_ts is None:
        ref = float(values.max())
    elif pd.api.types.is_datetime64_any_dtype(pd.Series([ref_ts])):
        ref = pd.Timestamp(ref_ts).value / 1e9
    else:
        ref = float(ref_ts)
    seconds_per_day = infer_seconds_per_day(ts)
    age_days = np.maximum(0.0, (ref - values.to_numpy(dtype=float)) / seconds_per_day)
    return np.exp(-np.log(2.0) * age_days / max(half_life_days, 1e-6))


def interaction_strength(df: pd.DataFrame, half_life_days: float | None = None, ref_ts=None) -> np.ndarray:
    base = (
        1.0
        + 3.0 * df["is_purchased"].astype(float).to_numpy()
        + np.clip(df["rating"].astype(float).to_numpy(), 0.0, 5.0) / 5.0
    )
    if half_life_days is None:
        return base
    return base * recency_decay(df["timestamp"], ref_ts=ref_ts, half_life_days=half_life_days)


def validate_submission(sub: pd.DataFrame, test_users: pd.DataFrame, top_k: int = 20) -> dict:
    required_cols = ["user_id", "item_id"]
    if list(sub.columns) != required_cols:
        raise ValueError(f"Submission columns must be {required_cols}, got {list(sub.columns)}")
    if sub[required_cols].isna().any().any():
        raise ValueError("Submission contains null user_id/item_id")

    counts = sub.groupby("user_id")["item_id"].size()
    expected_users = set(test_users["user_id"].astype(np.int64))
    got_users = set(counts.index.astype(np.int64))
    if expected_users != got_users:
        missing = len(expected_users - got_users)
        extra = len(got_users - expected_users)
        raise ValueError(f"Submission user mismatch: missing={missing}, extra={extra}")
    if not (counts == top_k).all():
        bad = int((counts != top_k).sum())
        raise ValueError(f"{bad} users do not have exactly {top_k} rows")
    unique_counts = sub.groupby("user_id")["item_id"].nunique()
    if not (unique_counts == top_k).all():
        bad = int((unique_counts != top_k).sum())
        raise ValueError(f"{bad} users do not have {top_k} unique items")
    return {"rows": int(len(sub)), "users": int(len(counts)), "top_k": int(top_k)}
