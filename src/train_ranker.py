from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .candidates import build_all_candidates
from .config import load_config
from .data import load_items, load_train, train_columns_for_config
from .features import align_feature_matrix, build_features, select_feature_columns
from .utils import ensure_dir, save_json, set_seed
from .validation import build_truth, make_time_split, ndcg_at_k, topk_from_scores


def select_users_for_ranker(
    target: pd.DataFrame,
    base_train: pd.DataFrame,
    max_users: int | None,
    seed: int,
) -> np.ndarray:
    users = target["user_id"].drop_duplicates().astype(np.int64)
    seen_users = pd.Series(base_train["user_id"].unique(), dtype=np.int64)
    users = users[users.isin(seen_users)]
    if max_users is None or max_users <= 0 or len(users) <= max_users:
        return users.to_numpy(dtype=np.int64)

    rng = np.random.default_rng(seed)
    sampled = rng.choice(users.to_numpy(dtype=np.int64), size=max_users, replace=False)
    return np.sort(sampled).astype(np.int64)


def filter_target_to_users(target: pd.DataFrame, users: np.ndarray) -> pd.DataFrame:
    return target[target["user_id"].isin(set(int(u) for u in users))].copy()


def attach_labels(features: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    labeled = features.merge(truth, on=["user_id", "item_id"], how="left")
    labeled["label"] = labeled["gain"].fillna(0.0)
    labeled = labeled.drop(columns=["gain"], errors="ignore")
    return labeled


def sample_negatives(df: pd.DataFrame, max_negatives_per_user: int, seed: int) -> pd.DataFrame:
    positives = df[df["label"] > 0].copy()
    negatives = df[df["label"] <= 0].copy()
    if positives.empty:
        raise ValueError("No positive labels in ranker training candidates")

    positives_users = positives["user_id"].drop_duplicates()
    negatives = negatives.merge(positives_users.to_frame(), on="user_id", how="inner")
    negatives = negatives.sort_values(["user_id", "score"], ascending=[True, False])
    negatives = negatives.groupby("user_id", as_index=False, sort=False).head(max_negatives_per_user * 3)
    if len(negatives):
        rng = np.random.default_rng(seed)
        sampled_parts = []
        for _, part in negatives.groupby("user_id", sort=False):
            n = min(max_negatives_per_user, len(part))
            take = rng.choice(part.index.to_numpy(), size=n, replace=False)
            sampled_parts.append(part.loc[take])
        negatives = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else negatives.iloc[:0]
    out = pd.concat([positives, negatives], ignore_index=True)
    group_has_positive = out.groupby("user_id")["label"].transform("max") > 0
    return out[group_has_positive].reset_index(drop=True)


def _group_sizes(df: pd.DataFrame) -> np.ndarray:
    return df.groupby("user_id", sort=False).size().to_numpy(dtype=np.int32)


def train_lightgbm_ranker(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None,
    feature_cols: List[str],
    cfg: dict,
):
    try:
        import lightgbm as lgb
    except Exception as exc:
        raise RuntimeError("LightGBM is required for ranker training. Install requirements.txt") from exc

    rank_cfg = cfg["ranker"]
    params = dict(rank_cfg["params"])
    params["seed"] = int(cfg.get("seed", 42))
    params["deterministic"] = True
    params["force_col_wise"] = True

    train_df = train_df.sort_values("user_id").reset_index(drop=True)
    X_train = align_feature_matrix(train_df, feature_cols)
    y_train = train_df["label"].astype(float)
    train_set = lgb.Dataset(X_train, label=y_train, group=_group_sizes(train_df), free_raw_data=False)

    valid_sets = []
    callbacks = [lgb.log_evaluation(period=50)]
    if valid_df is not None and not valid_df.empty and valid_df["label"].gt(0).any():
        valid_df = valid_df.sort_values("user_id").reset_index(drop=True)
        X_valid = align_feature_matrix(valid_df, feature_cols)
        y_valid = valid_df["label"].astype(float)
        valid_set = lgb.Dataset(X_valid, label=y_valid, group=_group_sizes(valid_df), reference=train_set)
        valid_sets.append(valid_set)
        callbacks.append(lgb.early_stopping(int(rank_cfg.get("early_stopping_rounds", 80))))

    model = lgb.train(
        params=params,
        train_set=train_set,
        num_boost_round=int(rank_cfg.get("num_boost_round", 1200)),
        valid_sets=valid_sets if valid_sets else None,
        valid_names=["valid"] if valid_sets else None,
        callbacks=callbacks,
    )
    return model


def build_labeled_ranker_frame(
    base_train: pd.DataFrame,
    target: pd.DataFrame,
    items: pd.DataFrame,
    cfg: dict,
    include_als: bool,
    max_users: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    users = select_users_for_ranker(
        target,
        base_train,
        max_users=max_users,
        seed=int(cfg.get("seed", 42)),
    )
    target = filter_target_to_users(target, users)
    print(f"[INFO] building labeled frame for {len(users):,} users and {len(target):,} target rows")
    candidates, item_pop = build_all_candidates(base_train, items, users, cfg, include_als=include_als)
    features = build_features(candidates, base_train, items, item_pop, cfg)
    truth = build_truth(target, gain=cfg["validation"].get("gain", "binary"))
    return attach_labels(features, truth), truth


def evaluate_predictions(features: pd.DataFrame, truth: pd.DataFrame, k: int, score_col: str) -> float:
    pred = topk_from_scores(features[["user_id", "item_id", score_col]], k=k, score_col=score_col)
    return ndcg_at_k(pred, truth, k=k, score_col=score_col)


def run_validation(cfg: dict) -> Dict[str, float]:
    set_seed(int(cfg.get("seed", 42)))
    artifacts = ensure_dir(Path(cfg["paths"]["artifacts_dir"]))
    models_dir = ensure_dir(artifacts / "models")

    train = load_train(cfg["paths"]["train"], columns=train_columns_for_config(cfg))
    items = load_items(cfg["paths"]["items"])
    outer_train, outer_valid, outer_cutoff = make_time_split(
        train, valid_frac=float(cfg["validation"].get("valid_frac", 0.12))
    )
    del train
    gc.collect()
    ranker_base, ranker_target, ranker_cutoff = make_time_split(
        outer_train, valid_frac=float(cfg["validation"].get("ranker_target_frac", 0.10))
    )

    print(f"[INFO] outer_train={len(outer_train):,}, outer_valid={len(outer_valid):,}, cutoff={outer_cutoff}")
    print(f"[INFO] ranker_base={len(ranker_base):,}, ranker_target={len(ranker_target):,}, cutoff={ranker_cutoff}")

    train_labeled, _ = build_labeled_ranker_frame(
        ranker_base,
        ranker_target,
        items,
        cfg,
        include_als=bool(cfg["candidates"].get("als_enabled", True)),
        max_users=int(cfg["validation"].get("max_train_users", 0) or 0),
    )
    train_labeled = sample_negatives(
        train_labeled,
        max_negatives_per_user=int(cfg["negative_sampling"].get("max_negatives_per_user", 160)),
        seed=int(cfg.get("seed", 42)),
    )
    feature_cols = select_feature_columns(train_labeled)

    valid_users = select_users_for_ranker(
        outer_valid,
        outer_train,
        max_users=int(cfg["validation"].get("max_eval_users", 0) or 0),
        seed=int(cfg.get("seed", 42)) + 17,
    )
    outer_valid_eval = filter_target_to_users(outer_valid, valid_users)
    print(f"[INFO] evaluating on {len(valid_users):,} users and {len(outer_valid_eval):,} validation rows")
    valid_candidates, valid_item_pop = build_all_candidates(
        outer_train,
        items,
        valid_users,
        cfg,
        include_als=bool(cfg["candidates"].get("als_enabled", True)),
    )
    valid_features = build_features(valid_candidates, outer_train, items, valid_item_pop, cfg)
    valid_truth = build_truth(outer_valid_eval, gain=cfg["validation"].get("gain", "binary"))
    valid_labeled = attach_labels(valid_features, valid_truth)

    k = int(cfg["validation"].get("k", 20))
    metrics: Dict[str, float] = {
        "outer_cutoff": float(outer_cutoff),
        "ranker_cutoff": float(ranker_cutoff),
        "train_rows": float(len(train_labeled)),
        "valid_candidate_rows": float(len(valid_features)),
        "train_users_sampled": float(train_labeled["user_id"].nunique()),
        "valid_users_sampled": float(len(valid_users)),
        "baseline_source_ndcg": evaluate_predictions(valid_features, valid_truth, k=k, score_col="score"),
    }

    model = train_lightgbm_ranker(train_labeled, valid_labeled, feature_cols, cfg)
    valid_features["ranker_score"] = model.predict(
        align_feature_matrix(valid_features, feature_cols),
        num_iteration=getattr(model, "best_iteration", None),
    )
    metrics["ranker_ndcg"] = evaluate_predictions(valid_features, valid_truth, k=k, score_col="ranker_score")

    model_path = models_dir / "lgbm_valid.txt"
    model.save_model(str(model_path))
    save_json({"feature_cols": feature_cols}, models_dir / "lgbm_valid_features.json")
    save_json(metrics, artifacts / "validation_metrics.json")
    valid_features[["user_id", "item_id", "score", "ranker_score"]].to_parquet(
        artifacts / "validation_predictions.pq", index=False
    )
    print(f"[INFO] metrics={metrics}")
    return metrics


def train_final(cfg: dict) -> Dict[str, float]:
    set_seed(int(cfg.get("seed", 42)))
    artifacts = ensure_dir(Path(cfg["paths"]["artifacts_dir"]))
    models_dir = ensure_dir(artifacts / "models")

    train = load_train(cfg["paths"]["train"], columns=train_columns_for_config(cfg))
    items = load_items(cfg["paths"]["items"])
    ranker_base, ranker_target, ranker_cutoff = make_time_split(
        train, valid_frac=float(cfg["validation"].get("ranker_target_frac", 0.10))
    )
    del train
    gc.collect()
    print(f"[INFO] final ranker_base={len(ranker_base):,}, ranker_target={len(ranker_target):,}")

    train_labeled, _ = build_labeled_ranker_frame(
        ranker_base,
        ranker_target,
        items,
        cfg,
        include_als=bool(cfg["candidates"].get("als_enabled", True)),
        max_users=int(cfg["validation"].get("max_train_users", 0) or 0),
    )
    train_labeled = sample_negatives(
        train_labeled,
        max_negatives_per_user=int(cfg["negative_sampling"].get("max_negatives_per_user", 160)),
        seed=int(cfg.get("seed", 42)),
    )
    gc.collect()
    feature_cols = select_feature_columns(train_labeled)
    model = train_lightgbm_ranker(train_labeled, valid_df=None, feature_cols=feature_cols, cfg=cfg)

    model_path = models_dir / "lgbm_final.txt"
    model.save_model(str(model_path))
    save_json({"feature_cols": feature_cols}, models_dir / "lgbm_final_features.json")
    info = {
        "ranker_cutoff": float(ranker_cutoff),
        "train_rows": float(len(train_labeled)),
        "train_users_sampled": float(train_labeled["user_id"].nunique()),
        "feature_count": float(len(feature_cols)),
    }
    save_json(info, artifacts / "final_training_info.json")
    print(f"[INFO] saved final model to {model_path}")
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["validate", "final", "both"], default="both")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode in {"validate", "both"}:
        run_validation(cfg)
    if args.mode in {"final", "both"}:
        train_final(cfg)


if __name__ == "__main__":
    main()
