from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .data import (
    LIST_COLUMNS,
    explode_list_column,
    interaction_strength,
    normalize_list_value,
)
from .utils import optional_tqdm, set_seed


CandidateFrame = pd.DataFrame


def empty_candidates() -> CandidateFrame:
    return pd.DataFrame(
        {
            "user_id": pd.Series(dtype=np.int64),
            "item_id": pd.Series(dtype=np.int64),
            "source": pd.Series(dtype=object),
            "source_score": pd.Series(dtype=float),
            "source_rank": pd.Series(dtype=np.int32),
        }
    )


def add_source_rank(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return empty_candidates()
    out = df.copy()
    out["source_score"] = out["source_score"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out = out.sort_values(["user_id", "source", "source_score"], ascending=[True, True, False])
    out["source_rank"] = out.groupby(["user_id", "source"]).cumcount().astype(np.int32) + 1
    return out[["user_id", "item_id", "source", "source_score", "source_rank"]]


def compute_item_popularity(
    train: pd.DataFrame,
    half_life_days: float = 30.0,
    ref_ts=None,
) -> pd.DataFrame:
    tmp = train[["user_id", "item_id", "is_purchased", "rating", "timestamp"]].copy()
    tmp["_has_rating"] = (tmp["rating"] > 0).astype(np.int16)
    tmp["_rating_value"] = tmp["rating"].clip(0, 5).astype(float)
    tmp["_strength"] = interaction_strength(tmp, half_life_days=None)
    tmp["_decayed_strength"] = interaction_strength(tmp, half_life_days=half_life_days, ref_ts=ref_ts)

    stats = tmp.groupby("item_id", as_index=False).agg(
        interactions=("user_id", "size"),
        unique_users=("user_id", "nunique"),
        purchases=("is_purchased", "sum"),
        rating_count=("_has_rating", "sum"),
        rating_sum=("_rating_value", "sum"),
        pop_score=("_strength", "sum"),
        recent_pop_score=("_decayed_strength", "sum"),
        first_ts=("timestamp", "min"),
        last_ts=("timestamp", "max"),
    )
    stats["avg_rating"] = stats["rating_sum"] / stats["rating_count"].replace(0, np.nan)
    stats["avg_rating"] = stats["avg_rating"].fillna(0.0)
    stats["purchase_rate"] = stats["purchases"] / stats["interactions"].replace(0, np.nan)
    stats["purchase_rate"] = stats["purchase_rate"].fillna(0.0)
    stats["rated_score"] = stats["rating_sum"] + np.log1p(stats["rating_count"])
    return stats


def top_items(popularity: pd.DataFrame, score_col: str, top_k: int) -> pd.DataFrame:
    if popularity.empty:
        return pd.DataFrame({"item_id": [], "source_score": []})
    out = popularity[["item_id", score_col]].copy()
    out = out.sort_values(score_col, ascending=False).head(top_k)
    out = out.rename(columns={score_col: "source_score"})
    return out


def generate_popular_candidates(
    users: Sequence[int],
    items_scores: pd.DataFrame,
    source: str,
) -> CandidateFrame:
    users = np.asarray(users, dtype=np.int64)
    if len(users) == 0 or items_scores.empty:
        return empty_candidates()
    item_ids = items_scores["item_id"].to_numpy(dtype=np.int64)
    scores = items_scores["source_score"].to_numpy(dtype=float)
    df = pd.DataFrame(
        {
            "user_id": np.repeat(users, len(item_ids)),
            "item_id": np.tile(item_ids, len(users)),
            "source_score": np.tile(scores, len(users)),
        }
    )
    df["source"] = source
    return add_source_rank(df)


def generate_content_candidates(
    train: pd.DataFrame,
    items: pd.DataFrame,
    users: Sequence[int],
    item_popularity: pd.DataFrame,
    list_col: str,
    source: str,
    top_entities_per_user: int = 6,
    top_items_per_entity: int = 45,
    half_life_days: float = 30.0,
) -> CandidateFrame:
    users_df = pd.DataFrame({"user_id": np.asarray(users, dtype=np.int64)})
    entity_col = f"{list_col}_value"
    item_entity = explode_list_column(items, "item_id", list_col, entity_col)
    if item_entity.empty:
        return empty_candidates()

    item_scores = item_entity.merge(
        item_popularity[["item_id", "recent_pop_score", "pop_score"]],
        on="item_id",
        how="left",
    )
    item_scores["entity_item_score"] = (
        item_scores["recent_pop_score"].fillna(0.0) + 0.25 * item_scores["pop_score"].fillna(0.0)
    )
    entity_top = item_scores.sort_values(
        [entity_col, "entity_item_score"], ascending=[True, False]
    ).groupby(entity_col, as_index=False, sort=False).head(top_items_per_entity)

    # Filter to requested users before exploding history by item metadata. This is critical on Kaggle RAM.
    hist_base = train[["user_id", "item_id", "is_purchased", "rating", "timestamp"]].merge(
        users_df, on="user_id", how="inner"
    )
    if hist_base.empty:
        return empty_candidates()
    hist = hist_base.merge(item_entity, on="item_id", how="inner")
    if hist.empty:
        return empty_candidates()
    hist["_score"] = interaction_strength(hist, half_life_days=half_life_days)
    profile = hist.groupby(["user_id", entity_col], as_index=False)["_score"].sum()
    profile = profile.sort_values(["user_id", "_score"], ascending=[True, False])
    profile = profile.groupby("user_id", as_index=False, sort=False).head(top_entities_per_user)

    cand = profile.merge(entity_top[[entity_col, "item_id", "entity_item_score"]], on=entity_col, how="inner")
    if cand.empty:
        return empty_candidates()
    cand["source_score"] = cand["_score"] * np.log1p(cand["entity_item_score"].clip(lower=0.0))
    cand["source"] = source
    return add_source_rank(cand[["user_id", "item_id", "source", "source_score"]])


def build_item2item_neighbors(
    train: pd.DataFrame,
    max_users: int = 250000,
    last_items_per_user: int = 30,
    top_k: int = 80,
    seed: int = 42,
) -> Dict[int, List[Tuple[int, float]]]:
    set_seed(seed)
    cols = ["user_id", "item_id", "is_purchased", "rating", "timestamp"]
    if top_k <= 0 or max_users == 0:
        return {}
    hist = train[cols]
    if max_users and train["user_id"].nunique() > max_users:
        latest_users = (
            train[["user_id", "timestamp"]]
            .groupby("user_id", as_index=False)["timestamp"]
            .max()
            .sort_values("timestamp", ascending=False)
            .head(max_users)["user_id"]
        )
        hist = hist.merge(latest_users.to_frame(), on="user_id", how="inner")
    hist = hist.sort_values(["user_id", "timestamp"])
    hist = hist.groupby("user_id", as_index=False, sort=False).tail(last_items_per_user)
    hist["_strength"] = interaction_strength(hist)

    neighbors: Dict[int, Counter] = defaultdict(Counter)
    for _, part in optional_tqdm(hist.groupby("user_id", sort=False), desc="item2item users"):
        item_ids = part["item_id"].astype(int).to_numpy()
        strengths = part["_strength"].astype(float).to_numpy()
        n = len(item_ids)
        for i in range(n):
            src = int(item_ids[i])
            for j in range(n):
                if i == j:
                    continue
                dst = int(item_ids[j])
                distance = abs(i - j)
                score = strengths[j] / np.log2(2.0 + distance)
                neighbors[src][dst] += float(score)

    compact: Dict[int, List[Tuple[int, float]]] = {}
    for src, counter in neighbors.items():
        compact[src] = counter.most_common(top_k)
    return compact


def generate_item2item_candidates(
    train: pd.DataFrame,
    users: Sequence[int],
    neighbors: Dict[int, List[Tuple[int, float]]],
    last_items_per_user: int = 20,
) -> CandidateFrame:
    users_set = set(int(u) for u in users)
    hist = train[train["user_id"].isin(users_set)][
        ["user_id", "item_id", "is_purchased", "rating", "timestamp"]
    ].sort_values(["user_id", "timestamp"])
    if hist.empty:
        return empty_candidates()
    hist = hist.groupby("user_id", as_index=False, sort=False).tail(last_items_per_user)
    hist["_hist_strength"] = interaction_strength(hist)

    records = []
    for user_id, part in optional_tqdm(hist.groupby("user_id", sort=False), desc="item2item candidates"):
        scores: Counter = Counter()
        part = part.sort_values("timestamp", ascending=False)
        src_items = part["item_id"].astype(int).to_numpy()
        hist_strengths = part["_hist_strength"].astype(float).to_numpy()
        for pos, (src, strength) in enumerate(zip(src_items, hist_strengths)):
            src = int(src)
            hist_weight = float(strength) / np.log2(2.0 + pos)
            for dst, neigh_score in neighbors.get(src, []):
                scores[int(dst)] += hist_weight * float(neigh_score)
        for item_id, score in scores.items():
            records.append((int(user_id), int(item_id), "item2item", float(score)))
    if not records:
        return empty_candidates()
    df = pd.DataFrame(records, columns=["user_id", "item_id", "source", "source_score"])
    return add_source_rank(df)


def generate_user_impression_candidates(
    train: pd.DataFrame,
    users: Sequence[int],
    top_k: int = 80,
    last_rows_per_user: int = 30,
) -> CandidateFrame:
    if top_k <= 0 or "impressions" not in train.columns:
        return empty_candidates()
    users_set = set(int(u) for u in users)
    hist = train[train["user_id"].isin(users_set)][["user_id", "timestamp", "impressions"]].copy()
    if hist.empty:
        return empty_candidates()
    hist = hist.sort_values(["user_id", "timestamp"]).groupby("user_id", as_index=False, sort=False).tail(
        last_rows_per_user
    )
    hist["impressions"] = hist["impressions"].map(normalize_list_value)
    hist = hist.explode("impressions")
    hist = hist[hist["impressions"].notna()]
    if hist.empty:
        return empty_candidates()
    hist = hist.rename(columns={"impressions": "item_id"})
    hist["item_id"] = hist["item_id"].astype(np.int64)
    hist["_score"] = 1.0
    cand = hist.groupby(["user_id", "item_id"], as_index=False)["_score"].sum()
    cand = cand.sort_values(["user_id", "_score"], ascending=[True, False])
    cand = cand.groupby("user_id", as_index=False, sort=False).head(top_k)
    cand["source"] = "user_impression"
    cand = cand.rename(columns={"_score": "source_score"})
    return add_source_rank(cand[["user_id", "item_id", "source", "source_score"]])


def generate_als_candidates(
    train: pd.DataFrame,
    users: Sequence[int],
    top_k: int,
    cfg: dict,
    filter_already_liked_items: bool = True,
) -> CandidateFrame:
    context = fit_als_context(train, cfg)
    return generate_als_candidates_from_context(
        context,
        users,
        top_k=top_k,
        filter_already_liked_items=filter_already_liked_items,
    )


def fit_als_context(train: pd.DataFrame, cfg: dict) -> dict | None:
    try:
        from implicit.als import AlternatingLeastSquares
        from scipy.sparse import coo_matrix
    except Exception as exc:
        print(f"[WARN] implicit/scipy is not available, skipping ALS candidates: {exc}")
        return None

    if train.empty:
        return None

    als_cfg = cfg.get("als", {})
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    user_codes, user_uniques = pd.factorize(train["user_id"].astype(np.int64), sort=False)
    item_codes, item_uniques = pd.factorize(train["item_id"].astype(np.int64), sort=False)
    weights = interaction_strength(train).astype(np.float32) * float(als_cfg.get("alpha", 20.0))
    user_items = coo_matrix(
        (weights, (user_codes, item_codes)),
        shape=(len(user_uniques), len(item_uniques)),
    ).tocsr()

    model = AlternatingLeastSquares(
        factors=int(als_cfg.get("factors", 96)),
        regularization=float(als_cfg.get("regularization", 0.05)),
        iterations=int(als_cfg.get("iterations", 20)),
        random_state=seed,
    )
    model.fit(user_items, show_progress=True)

    user_to_code = {int(u): i for i, u in enumerate(user_uniques.astype(np.int64))}
    return {
        "model": model,
        "user_items": user_items,
        "user_to_code": user_to_code,
        "item_uniques": item_uniques.astype(np.int64),
    }


def generate_als_candidates_from_context(
    context: dict | None,
    users: Sequence[int],
    top_k: int,
    filter_already_liked_items: bool = True,
) -> CandidateFrame:
    if context is None:
        return empty_candidates()
    users = np.asarray(users, dtype=np.int64)
    if len(users) == 0:
        return empty_candidates()

    model = context["model"]
    user_items = context["user_items"]
    user_to_code = context["user_to_code"]
    item_uniques = context["item_uniques"]
    records = []
    for user_id in optional_tqdm(users, desc="ALS candidates"):
        code = user_to_code.get(int(user_id))
        if code is None:
            continue
        ids, scores = model.recommend(
            code,
            user_items[code],
            N=top_k,
            filter_already_liked_items=filter_already_liked_items,
        )
        for item_code, score in zip(ids, scores):
            if item_code < 0:
                continue
            records.append((int(user_id), int(item_uniques[item_code]), "als", float(score)))
    if not records:
        return empty_candidates()
    df = pd.DataFrame(records, columns=["user_id", "item_id", "source", "source_score"])
    return add_source_rank(df)


def get_seen_pairs(train: pd.DataFrame, users: Sequence[int] | None = None) -> pd.DataFrame:
    cols = ["user_id", "item_id"]
    if users is None:
        part = train[cols]
    else:
        users_set = set(int(u) for u in users)
        part = train[train["user_id"].isin(users_set)][cols]
    return part.drop_duplicates().assign(_seen=1)


def normalize_source_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["source_score"] = out["source_score"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    max_by_source = out.groupby("source")["source_score"].transform("max")
    min_by_source = out.groupby("source")["source_score"].transform("min")
    denom = (max_by_source - min_by_source).replace(0, np.nan)
    out["source_score_norm"] = ((out["source_score"] - min_by_source) / denom).fillna(0.0)
    out["source_score_norm"] += 1.0 / (out["source_rank"].astype(float) + 10.0)
    return out


def combine_candidate_sources(
    frames: Sequence[pd.DataFrame],
    cfg: dict,
    train_for_seen: pd.DataFrame | None = None,
    filter_seen: bool = True,
    per_user_limit: int = 700,
) -> pd.DataFrame:
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame({"user_id": [], "item_id": [], "score": []})
    all_cand = pd.concat(frames, ignore_index=True)
    all_cand = normalize_source_scores(all_cand)

    weights = cfg.get("features", {}).get("source_weights", {})
    all_cand["_source_weight"] = all_cand["source"].map(weights).fillna(1.0).astype(float)
    all_cand["_weighted"] = all_cand["source_score_norm"] * all_cand["_source_weight"]

    base = all_cand.groupby(["user_id", "item_id"], as_index=False).agg(
        score=("_weighted", "sum"),
        source_count=("source", "nunique"),
        source_score_max=("source_score_norm", "max"),
        source_rank_min=("source_rank", "min"),
    )

    source_scores = all_cand.pivot_table(
        index=["user_id", "item_id"],
        columns="source",
        values="source_score_norm",
        aggfunc="max",
        fill_value=0.0,
    )
    source_scores.columns = [f"src_{col}_score" for col in source_scores.columns]
    source_scores = source_scores.reset_index()

    source_ranks = all_cand.pivot_table(
        index=["user_id", "item_id"],
        columns="source",
        values="source_rank",
        aggfunc="min",
        fill_value=999999,
    )
    source_ranks.columns = [f"src_{col}_rank" for col in source_ranks.columns]
    source_ranks = source_ranks.reset_index()

    out = base.merge(source_scores, on=["user_id", "item_id"], how="left")
    out = out.merge(source_ranks, on=["user_id", "item_id"], how="left")

    if filter_seen and train_for_seen is not None and not train_for_seen.empty:
        seen = get_seen_pairs(train_for_seen, users=out["user_id"].unique())
        out = out.merge(seen, on=["user_id", "item_id"], how="left")
        out = out[out["_seen"].isna()].drop(columns=["_seen"])

    out = out.sort_values(["user_id", "score"], ascending=[True, False])
    out = out.groupby("user_id", as_index=False, sort=False).head(per_user_limit)
    return out.reset_index(drop=True)


def build_all_candidates(
    train: pd.DataFrame,
    items: pd.DataFrame,
    users: Sequence[int],
    cfg: dict,
    include_als: bool = True,
    candidate_context: dict | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cand_cfg = cfg.get("candidates", {})
    feat_cfg = cfg.get("features", {})
    half_life = float(feat_cfg.get("popularity_half_life_days", 30))
    users = np.asarray(users, dtype=np.int64)

    item_pop = (
        candidate_context.get("item_popularity")
        if candidate_context is not None and candidate_context.get("item_popularity") is not None
        else compute_item_popularity(train, half_life_days=half_life)
    )
    frames: List[pd.DataFrame] = []
    frames.append(
        generate_popular_candidates(
            users, top_items(item_pop, "pop_score", int(cand_cfg.get("popular_top_k", 120))), "popular_global"
        )
    )
    frames.append(
        generate_popular_candidates(
            users,
            top_items(item_pop, "recent_pop_score", int(cand_cfg.get("recent_top_k", 120))),
            "popular_recent",
        )
    )
    frames.append(
        generate_popular_candidates(
            users,
            top_items(item_pop.assign(purchase_score=item_pop["purchases"]), "purchase_score", int(cand_cfg.get("purchased_top_k", 80))),
            "popular_purchased",
        )
    )
    frames.append(
        generate_popular_candidates(
            users,
            top_items(item_pop, "rated_score", int(cand_cfg.get("rated_top_k", 80))),
            "popular_rated",
        )
    )

    for list_col, source in [
        ("category_tags", "content_category_tags"),
        ("author_ids", "content_author_ids"),
        ("series_id", "content_series_id"),
    ]:
        if list_col in items.columns:
            frames.append(
                generate_content_candidates(
                    train=train,
                    items=items,
                    users=users,
                    item_popularity=item_pop,
                    list_col=list_col,
                    source=source,
                    top_entities_per_user=int(cand_cfg.get("content_top_entities_per_user", 6)),
                    top_items_per_entity=int(cand_cfg.get("content_top_items_per_entity", 45)),
                    half_life_days=half_life,
                )
            )

    if int(cand_cfg.get("item2item_top_k", 60)) > 0:
        neighbors = (
            candidate_context.get("item2item_neighbors")
            if candidate_context is not None and candidate_context.get("item2item_neighbors") is not None
            else build_item2item_neighbors(
                train,
                max_users=int(cand_cfg.get("item2item_max_users", 250000)),
                last_items_per_user=int(cand_cfg.get("item2item_last_items", 20)),
                top_k=int(cand_cfg.get("item2item_top_k", 60)),
                seed=int(cfg.get("seed", 42)),
            )
        )
        frames.append(
            generate_item2item_candidates(
                train,
                users,
                neighbors,
                last_items_per_user=int(cand_cfg.get("item2item_last_items", 20)),
            )
        )

    if int(cand_cfg.get("user_impression_top_k", 80)) > 0:
        frames.append(
            generate_user_impression_candidates(
                train,
                users,
                top_k=int(cand_cfg.get("user_impression_top_k", 80)),
            )
        )

    if include_als and bool(cand_cfg.get("als_enabled", True)):
        als_context = candidate_context.get("als") if candidate_context is not None else None
        if als_context is None and candidate_context is None:
            frames.append(
                generate_als_candidates(
                    train,
                    users,
                    top_k=int(cand_cfg.get("als_top_k", 120)),
                    cfg=cfg,
                    filter_already_liked_items=bool(cand_cfg.get("filter_seen", True)),
                )
            )
        else:
            frames.append(
                generate_als_candidates_from_context(
                    als_context,
                    users,
                    top_k=int(cand_cfg.get("als_top_k", 120)),
                    filter_already_liked_items=bool(cand_cfg.get("filter_seen", True)),
                )
            )

    combined = combine_candidate_sources(
        frames,
        cfg,
        train_for_seen=train,
        filter_seen=bool(cand_cfg.get("filter_seen", True)),
        per_user_limit=int(cand_cfg.get("per_user_limit", 700)),
    )
    return combined, item_pop


def build_candidate_context(
    train: pd.DataFrame,
    items: pd.DataFrame,
    cfg: dict,
    include_als: bool = True,
) -> dict:
    cand_cfg = cfg.get("candidates", {})
    feat_cfg = cfg.get("features", {})
    half_life = float(feat_cfg.get("popularity_half_life_days", 30))
    context = {
        "item_popularity": compute_item_popularity(train, half_life_days=half_life),
        "item2item_neighbors": build_item2item_neighbors(
            train,
            max_users=int(cand_cfg.get("item2item_max_users", 250000)),
            last_items_per_user=int(cand_cfg.get("item2item_last_items", 20)),
            top_k=int(cand_cfg.get("item2item_top_k", 60)),
            seed=int(cfg.get("seed", 42)),
        )
        if int(cand_cfg.get("item2item_top_k", 60)) > 0
        else {},
        "als": None,
    }
    if include_als and bool(cand_cfg.get("als_enabled", True)):
        context["als"] = fit_als_context(train, cfg)
    return context
