from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from .data import interaction_strength, timestamp_to_numeric


def make_time_split(
    df: pd.DataFrame,
    valid_frac: float = 0.12,
    cutoff=None,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    if not 0.0 < valid_frac < 1.0 and cutoff is None:
        raise ValueError("valid_frac must be in (0, 1) when cutoff is not provided")

    ts_num = timestamp_to_numeric(df["timestamp"])
    cutoff_num = float(cutoff) if cutoff is not None else float(ts_num.quantile(1.0 - valid_frac))
    train_mask = ts_num <= cutoff_num
    train_part = df.loc[train_mask].copy()
    valid_part = df.loc[~train_mask].copy()
    return train_part, valid_part, cutoff_num


def add_gain(valid_df: pd.DataFrame, gain: str = "binary") -> pd.DataFrame:
    out = valid_df[["user_id", "item_id", "is_purchased", "rating"]].copy()
    if gain == "binary":
        out["gain"] = 1.0
    elif gain == "weighted":
        out["gain"] = interaction_strength(out).astype(float)
    else:
        raise ValueError(f"Unknown gain mode: {gain}")
    return out


def build_truth(valid_df: pd.DataFrame, gain: str = "binary") -> pd.DataFrame:
    truth = add_gain(valid_df, gain=gain)
    truth = truth.groupby(["user_id", "item_id"], as_index=False)["gain"].max()
    return truth


def ndcg_at_k(
    pred_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    k: int = 20,
    score_col: str = "score",
) -> float:
    if truth_df.empty:
        return 0.0
    if not {"user_id", "item_id"}.issubset(pred_df.columns):
        raise ValueError("pred_df must contain user_id and item_id")
    if not {"user_id", "item_id", "gain"}.issubset(truth_df.columns):
        raise ValueError("truth_df must contain user_id, item_id and gain")

    pred = pred_df[["user_id", "item_id"] + ([score_col] if score_col in pred_df.columns else [])].copy()
    if score_col in pred.columns:
        pred = pred.sort_values(["user_id", score_col], ascending=[True, False])
    pred = pred.drop_duplicates(["user_id", "item_id"], keep="first")
    pred = pred.groupby("user_id", as_index=False, sort=False).head(k)

    truth_map: Dict[int, Dict[int, float]] = {}
    ideal_map: Dict[int, float] = {}
    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    for user_id, part in truth_df.groupby("user_id"):
        gains = part["gain"].astype(float).to_numpy()
        items = part["item_id"].astype(int).to_numpy()
        truth_map[int(user_id)] = {int(item): float(gain) for item, gain in zip(items, gains)}
        ideal = np.sort(gains)[::-1][:k]
        ideal_map[int(user_id)] = float(np.sum(ideal * discounts[: len(ideal)]))

    dcg_map = {int(user_id): 0.0 for user_id in truth_map}
    for user_id, part in pred.groupby("user_id", sort=False):
        user_id = int(user_id)
        rel = truth_map.get(user_id)
        if not rel:
            continue
        dcg = 0.0
        for rank, item_id in enumerate(part["item_id"].astype(int).to_numpy()[:k]):
            gain = rel.get(int(item_id), 0.0)
            if gain:
                dcg += gain * discounts[rank]
        dcg_map[user_id] = dcg

    values = []
    for user_id, idcg in ideal_map.items():
        values.append(0.0 if idcg <= 0.0 else dcg_map.get(user_id, 0.0) / idcg)
    return float(np.mean(values)) if values else 0.0


def topk_from_scores(df: pd.DataFrame, k: int = 20, score_col: str = "score") -> pd.DataFrame:
    out = df.sort_values(["user_id", score_col], ascending=[True, False])
    out = out.drop_duplicates(["user_id", "item_id"], keep="first")
    out = out.groupby("user_id", sort=False, as_index=False).head(k)
    return out[["user_id", "item_id", score_col]]

