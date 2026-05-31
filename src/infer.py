from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .candidates import build_all_candidates, build_candidate_context
from .config import load_config
from .data import load_items, load_test_users, load_train, train_columns_for_config, validate_submission
from .features import align_feature_matrix, build_feature_context, build_features
from .utils import ensure_dir, read_json, save_json, set_seed


def load_lightgbm_model(model_path: Path, features_path: Path):
    if not model_path.exists() or not features_path.exists():
        print(f"[WARN] ranker artifacts not found: {model_path}, {features_path}. Using source-score baseline.")
        return None, []
    try:
        import lightgbm as lgb
    except Exception as exc:
        print(f"[WARN] LightGBM is not available, using source-score baseline: {exc}")
        return None, []
    model = lgb.Booster(model_file=str(model_path))
    feature_cols = read_json(features_path)["feature_cols"]
    return model, feature_cols


def build_seen_map(train: pd.DataFrame, users: Sequence[int], enabled: bool) -> Dict[int, Set[int]]:
    if not enabled:
        return {}
    part = train[train["user_id"].isin(set(int(u) for u in users))][["user_id", "item_id"]].drop_duplicates()
    seen: Dict[int, Set[int]] = {}
    for user_id, group in part.groupby("user_id", sort=False):
        seen[int(user_id)] = set(group["item_id"].astype(int).tolist())
    return seen


def topk_with_fallback(
    scored: pd.DataFrame,
    users: Sequence[int],
    fallback_items: Sequence[int],
    top_k: int,
    seen_map: Dict[int, Set[int]] | None = None,
) -> pd.DataFrame:
    seen_map = seen_map or {}
    scored = scored.sort_values(["user_id", "final_score"], ascending=[True, False])
    grouped = {int(user_id): part for user_id, part in scored.groupby("user_id", sort=False)}

    rows: List[Tuple[int, int]] = []
    for user_id in users:
        uid = int(user_id)
        used: Set[int] = set()
        seen = seen_map.get(uid, set())
        if uid in grouped:
            for item_id in grouped[uid]["item_id"].astype(int).to_numpy():
                if item_id in used or item_id in seen:
                    continue
                rows.append((uid, int(item_id)))
                used.add(int(item_id))
                if len(used) == top_k:
                    break
        if len(used) < top_k:
            for item_id in fallback_items:
                item_id = int(item_id)
                if item_id in used or item_id in seen:
                    continue
                rows.append((uid, item_id))
                used.add(item_id)
                if len(used) == top_k:
                    break
        if len(used) < top_k:
            for item_id in fallback_items:
                item_id = int(item_id)
                if item_id in used:
                    continue
                rows.append((uid, item_id))
                used.add(item_id)
                if len(used) == top_k:
                    break
    return pd.DataFrame(rows, columns=["user_id", "item_id"])


def infer_submission(
    cfg: dict,
    model_path: Path | None = None,
    features_path: Path | None = None,
    use_ranker: bool = True,
    include_als: bool = True,
) -> pd.DataFrame:
    set_seed(int(cfg.get("seed", 42)))
    artifacts = ensure_dir(Path(cfg["paths"]["artifacts_dir"]))
    models_dir = ensure_dir(artifacts / "models")
    model_path = model_path or models_dir / "lgbm_final.txt"
    features_path = features_path or models_dir / "lgbm_final_features.json"

    train = load_train(cfg["paths"]["train"], columns=train_columns_for_config(cfg))
    items = load_items(cfg["paths"]["items"])
    test_users = load_test_users(cfg["paths"]["test_users"])
    users = test_users["user_id"].astype(np.int64).to_numpy()

    model, feature_cols = (None, [])
    if use_ranker:
        model, feature_cols = load_lightgbm_model(model_path, features_path)

    print("[INFO] building reusable candidate context")
    candidate_context = build_candidate_context(train, items, cfg, include_als=include_als)
    item_pop = candidate_context["item_popularity"]
    fallback_items = (
        item_pop.sort_values(["recent_pop_score", "pop_score"], ascending=False)["item_id"].astype(int).tolist()
    )

    feature_context = None
    if model is not None:
        print("[INFO] building reusable feature context")
        feature_context = build_feature_context(train, items, item_pop, cfg=cfg)

    top_k = int(cfg["submission"].get("top_k", 20))
    chunk_size = int(cfg["candidates"].get("inference_user_chunk_size", 15000))
    filter_seen = bool(cfg["candidates"].get("filter_seen", True))
    ranker_w = float(cfg["submission"].get("blend_ranker_weight", 0.82))
    source_w = float(cfg["submission"].get("blend_source_weight", 0.18))

    chunks = []
    for start in range(0, len(users), chunk_size):
        chunk_users = users[start : start + chunk_size]
        print(f"[INFO] inference users {start:,}-{start + len(chunk_users):,}/{len(users):,}")
        candidates, _ = build_all_candidates(
            train,
            items,
            chunk_users,
            cfg,
            include_als=include_als,
            candidate_context=candidate_context,
        )
        if model is not None and feature_cols:
            features = build_features(candidates, train, items, item_pop, cfg, feature_context=feature_context)
            features["ranker_score"] = model.predict(align_feature_matrix(features, feature_cols))
            features["final_score"] = ranker_w * features["ranker_score"] + source_w * features["score"]
        else:
            features = candidates.copy()
            features["final_score"] = features["score"]

        seen_map = build_seen_map(train, chunk_users, enabled=filter_seen)
        chunks.append(topk_with_fallback(features, chunk_users, fallback_items, top_k=top_k, seen_map=seen_map))

    submission = pd.concat(chunks, ignore_index=True)
    stats = validate_submission(submission, test_users, top_k=top_k)
    save_json(stats, artifacts / "submission_validation.json")
    return submission


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--features-path", default=None)
    parser.add_argument("--no-ranker", action="store_true")
    parser.add_argument("--disable-als", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output = Path(args.output or cfg["paths"]["submission"])
    sub = infer_submission(
        cfg,
        model_path=Path(args.model_path) if args.model_path else None,
        features_path=Path(args.features_path) if args.features_path else None,
        use_ranker=not args.no_ranker,
        include_als=not args.disable_als,
    )
    sub.to_csv(output, index=False)
    print(f"[INFO] saved {len(sub):,} rows to {output}")


if __name__ == "__main__":
    main()
