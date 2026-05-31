from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .data import LIST_COLUMNS, explode_list_column, interaction_strength, normalize_list_value, timestamp_to_numeric
from .utils import optional_tqdm


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _span_and_recency(first_ts: pd.Series, last_ts: pd.Series, ref_ts_num: float) -> Tuple[np.ndarray, np.ndarray]:
    first_num = timestamp_to_numeric(first_ts).to_numpy(dtype=float)
    last_num = timestamp_to_numeric(last_ts).to_numpy(dtype=float)
    span = np.maximum(0.0, last_num - first_num)
    recency = np.maximum(0.0, ref_ts_num - last_num)
    return span, recency


def compute_user_features(
    train: pd.DataFrame,
    items: pd.DataFrame,
    include_entity_features: bool = True,
) -> pd.DataFrame:
    tmp = train[["user_id", "item_id", "is_purchased", "rating", "timestamp"]].copy()
    tmp["_has_rating"] = (tmp["rating"] > 0).astype(np.int16)
    tmp["_rating_value"] = tmp["rating"].clip(0, 5).astype(float)
    ref_ts_num = float(timestamp_to_numeric(tmp["timestamp"]).max())

    user = tmp.groupby("user_id", as_index=False).agg(
        user_interactions=("item_id", "size"),
        user_unique_items=("item_id", "nunique"),
        user_purchases=("is_purchased", "sum"),
        user_rating_count=("_has_rating", "sum"),
        user_rating_sum=("_rating_value", "sum"),
        user_first_ts=("timestamp", "min"),
        user_last_ts=("timestamp", "max"),
    )
    user["user_avg_rating"] = _safe_div(user["user_rating_sum"], user["user_rating_count"])
    user["user_purchase_rate"] = _safe_div(user["user_purchases"], user["user_interactions"])
    user["user_active_span"], user["user_recency"] = _span_and_recency(
        user["user_first_ts"], user["user_last_ts"], ref_ts_num
    )
    user = user.drop(columns=["user_first_ts", "user_last_ts"])

    if include_entity_features:
        for list_col in LIST_COLUMNS:
            if list_col not in items.columns:
                continue
            entity_col = f"{list_col}_value"
            item_entity = explode_list_column(items, "item_id", list_col, entity_col)
            if item_entity.empty:
                user[f"user_{list_col}_nunique"] = 0
                continue
            hist = tmp[["user_id", "item_id"]].merge(item_entity, on="item_id", how="inner")
            nunique = hist.groupby("user_id", as_index=False)[entity_col].nunique()
            nunique = nunique.rename(columns={entity_col: f"user_{list_col}_nunique"})
            user = user.merge(nunique, on="user_id", how="left")
    return user.fillna(0.0)


def compute_item_features(item_popularity: pd.DataFrame, items: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    item = item_popularity.copy()
    ref_ts_num = float(timestamp_to_numeric(train["timestamp"]).max())
    item["item_active_span"], item["item_recency"] = _span_and_recency(
        item["first_ts"], item["last_ts"], ref_ts_num
    )
    item = item.drop(columns=["first_ts", "last_ts"], errors="ignore")
    item = item.rename(
        columns={
            "interactions": "item_interactions",
            "unique_users": "item_unique_users",
            "purchases": "item_purchases",
            "rating_count": "item_rating_count",
            "rating_sum": "item_rating_sum",
            "pop_score": "item_pop_score",
            "recent_pop_score": "item_recent_pop_score",
            "avg_rating": "item_avg_rating",
            "purchase_rate": "item_purchase_rate",
            "rated_score": "item_rated_score",
        }
    )
    for list_col in LIST_COLUMNS:
        if list_col in items.columns:
            lengths = items[["item_id", list_col]].copy()
            lengths[f"item_{list_col}_len"] = lengths[list_col].map(len)
            item = item.merge(lengths[["item_id", f"item_{list_col}_len"]], on="item_id", how="left")
    return item.fillna(0.0)


def compute_pair_history_features(train: pd.DataFrame) -> pd.DataFrame:
    tmp = train[["user_id", "item_id", "is_purchased", "rating", "timestamp"]].copy()
    tmp["_has_rating"] = (tmp["rating"] > 0).astype(np.int16)
    tmp["_rating_value"] = tmp["rating"].clip(0, 5).astype(float)
    ref_ts_num = float(timestamp_to_numeric(tmp["timestamp"]).max())
    pair = tmp.groupby(["user_id", "item_id"], as_index=False).agg(
        ui_interactions=("timestamp", "size"),
        ui_purchases=("is_purchased", "sum"),
        ui_rating_count=("_has_rating", "sum"),
        ui_rating_max=("_rating_value", "max"),
        ui_first_ts=("timestamp", "min"),
        ui_last_ts=("timestamp", "max"),
    )
    pair["ui_active_span"], pair["ui_recency"] = _span_and_recency(
        pair["ui_first_ts"], pair["ui_last_ts"], ref_ts_num
    )
    return pair.drop(columns=["ui_first_ts", "ui_last_ts"]).fillna(0.0)


def empty_pair_history_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": pd.Series(dtype=np.int64),
            "item_id": pd.Series(dtype=np.int64),
        }
    )


def empty_impression_features() -> Tuple[pd.DataFrame, pd.DataFrame]:
    empty_item = pd.DataFrame({"item_id": pd.Series(dtype=np.int64)})
    empty_user = pd.DataFrame({"user_id": pd.Series(dtype=np.int64)})
    return empty_item, empty_user


def compute_impression_features(train: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "impressions" not in train.columns:
        return empty_impression_features()

    imp = train[["user_id", "item_id", "is_purchased", "impressions"]].copy()
    imp["impressions"] = imp["impressions"].map(normalize_list_value)
    imp_exp = imp[["user_id", "impressions"]].explode("impressions")
    imp_exp = imp_exp[imp_exp["impressions"].notna()].rename(columns={"impressions": "item_id"})
    if imp_exp.empty:
        return empty_impression_features()
    imp_exp["item_id"] = imp_exp["item_id"].astype(np.int64)

    item_imps = imp_exp.groupby("item_id", as_index=False).size().rename(columns={"size": "item_impressions"})
    clicks = train.groupby("item_id", as_index=False).agg(
        item_clicks=("user_id", "size"),
        item_purchases_from_clicks=("is_purchased", "sum"),
    )
    item_ctr = item_imps.merge(clicks, on="item_id", how="left").fillna(0.0)
    item_ctr["item_ctr"] = (item_ctr["item_clicks"] + 5.0) / (item_ctr["item_impressions"] + 100.0)
    item_ctr["item_cvr"] = (item_ctr["item_purchases_from_clicks"] + 2.0) / (item_ctr["item_impressions"] + 100.0)

    user_imps = imp_exp.groupby("user_id", as_index=False).size().rename(columns={"size": "user_impressions"})
    user_clicks = train.groupby("user_id", as_index=False).size().rename(columns={"size": "user_clicks"})
    user_ctr = user_imps.merge(user_clicks, on="user_id", how="left").fillna(0.0)
    user_ctr["user_ctr"] = (user_ctr["user_clicks"] + 5.0) / (user_ctr["user_impressions"] + 100.0)
    return item_ctr, user_ctr


def _build_user_entity_sets(
    train: pd.DataFrame,
    items: pd.DataFrame,
    list_col: str,
    top_n: int = 80,
) -> Dict[int, Set[int]]:
    entity_col = f"{list_col}_value"
    item_entity = explode_list_column(items, "item_id", list_col, entity_col)
    if item_entity.empty:
        return {}
    hist = train[["user_id", "item_id", "is_purchased", "rating", "timestamp"]].merge(
        item_entity, on="item_id", how="inner"
    )
    hist["_score"] = interaction_strength(hist)
    profile = hist.groupby(["user_id", entity_col], as_index=False)["_score"].sum()
    profile = profile.sort_values(["user_id", "_score"], ascending=[True, False])
    profile = profile.groupby("user_id", as_index=False, sort=False).head(top_n)
    out: Dict[int, Set[int]] = {}
    for user_id, part in profile.groupby("user_id", sort=False):
        out[int(user_id)] = set(part[entity_col].astype(int).tolist())
    return out


def _build_item_entity_maps(items: pd.DataFrame) -> Dict[str, Dict[int, Set[int]]]:
    maps: Dict[str, Dict[int, Set[int]]] = {}
    for list_col in LIST_COLUMNS:
        if list_col not in items.columns:
            continue
        maps[list_col] = {
            int(row.item_id): set(row._asdict()[list_col])
            for row in items[["item_id", list_col]].itertuples(index=False)
        }
    return maps


def build_feature_context(
    train: pd.DataFrame,
    items: pd.DataFrame,
    item_popularity: pd.DataFrame,
    cfg: dict | None = None,
) -> dict:
    feature_cfg = (cfg or {}).get("features", {})
    use_user_entity = bool(feature_cfg.get("use_user_entity_features", True))
    use_pair_history = bool(feature_cfg.get("use_pair_history_features", True))
    use_impressions = bool(feature_cfg.get("use_impression_features", True))
    use_content_overlap = bool(feature_cfg.get("use_content_overlap_features", True))

    item_maps = _build_item_entity_maps(items) if use_content_overlap else {}
    user_entity_sets = (
        {
            list_col: _build_user_entity_sets(train, items, list_col)
            for list_col in LIST_COLUMNS
            if list_col in items.columns
        }
        if use_content_overlap
        else {}
    )
    item_ctr, user_ctr = compute_impression_features(train) if use_impressions else empty_impression_features()
    return {
        "user_features": compute_user_features(train, items, include_entity_features=use_user_entity),
        "item_features": compute_item_features(item_popularity, items, train),
        "pair_history_features": compute_pair_history_features(train)
        if use_pair_history
        else empty_pair_history_features(),
        "item_ctr": item_ctr,
        "user_ctr": user_ctr,
        "item_maps": item_maps,
        "user_entity_sets": user_entity_sets,
        "use_content_overlap_features": use_content_overlap,
    }


def add_content_overlap_features(
    candidates: pd.DataFrame,
    train: pd.DataFrame,
    items: pd.DataFrame,
    feature_context: dict | None = None,
) -> pd.DataFrame:
    out = candidates.copy()
    item_maps = feature_context.get("item_maps", {}) if feature_context is not None else _build_item_entity_maps(items)
    user_entity_sets = feature_context.get("user_entity_sets", {}) if feature_context is not None else {}
    for list_col in LIST_COLUMNS:
        if list_col not in items.columns:
            continue
        user_sets = user_entity_sets.get(list_col)
        if user_sets is None:
            user_sets = _build_user_entity_sets(train, items, list_col)
        overlap_counts = []
        jaccards = []
        item_lens = []
        user_lens = []
        for user_id, item_id in optional_tqdm(
            zip(out["user_id"].to_numpy(), out["item_id"].to_numpy()),
            total=len(out),
            desc=f"overlap {list_col}",
        ):
            item_set = item_maps[list_col].get(int(item_id), set())
            user_set = user_sets.get(int(user_id), set())
            inter = len(item_set & user_set)
            union = len(item_set | user_set)
            overlap_counts.append(inter)
            jaccards.append(0.0 if union == 0 else inter / union)
            item_lens.append(len(item_set))
            user_lens.append(len(user_set))
        out[f"overlap_{list_col}_count"] = overlap_counts
        out[f"overlap_{list_col}_jaccard"] = jaccards
        out[f"candidate_{list_col}_len"] = item_lens
        out[f"user_profile_{list_col}_len"] = user_lens
    return out


def build_features(
    candidates: pd.DataFrame,
    train: pd.DataFrame,
    items: pd.DataFrame,
    item_popularity: pd.DataFrame,
    cfg: dict,
    feature_context: dict | None = None,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()

    out = candidates.copy()
    if feature_context is None:
        feature_context = build_feature_context(train, items, item_popularity, cfg=cfg)

    out = out.merge(feature_context["user_features"], on="user_id", how="left")
    out = out.merge(feature_context["item_features"], on="item_id", how="left")
    out = out.merge(feature_context["pair_history_features"], on=["user_id", "item_id"], how="left")
    out = out.merge(feature_context["item_ctr"], on="item_id", how="left")
    out = out.merge(feature_context["user_ctr"], on="user_id", how="left")
    if feature_context.get("use_content_overlap_features", True):
        out = add_content_overlap_features(out, train, items, feature_context=feature_context)

    source_rank_cols = [col for col in out.columns if col.startswith("src_") and col.endswith("_rank")]
    source_score_cols = [col for col in out.columns if col.startswith("src_") and col.endswith("_score")]
    out[source_rank_cols] = out[source_rank_cols].fillna(999999)
    out[source_score_cols] = out[source_score_cols].fillna(0.0)

    for col in out.columns:
        if out[col].dtype == bool:
            out[col] = out[col].astype(np.int8)
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    out[numeric_cols] = out[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def select_feature_columns(df: pd.DataFrame) -> List[str]:
    banned = {"user_id", "item_id", "label", "gain"}
    cols = []
    for col in df.columns:
        if col in banned:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def align_feature_matrix(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for col in feature_cols:
        if col not in out.columns:
            out[col] = 0.0
    return out[list(feature_cols)].replace([np.inf, -np.inf], np.nan).fillna(0.0)
