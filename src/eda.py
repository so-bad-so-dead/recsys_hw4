from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import LIST_COLUMNS, list_len, load_items, load_test_users, load_train, normalize_list_value
from .utils import ensure_dir, save_json


def impression_summary(train: pd.DataFrame) -> dict:
    if "impressions" not in train.columns:
        return {"present": False}
    lens = train["impressions"].map(lambda x: len(normalize_list_value(x)))
    contains_clicked = []
    for item_id, impressions in zip(train["item_id"].to_numpy(), train["impressions"].to_numpy()):
        imp = set(normalize_list_value(impressions))
        contains_clicked.append(int(item_id) in imp)
    return {
        "present": True,
        "missing_share": float((lens == 0).mean()),
        "mean_len": float(lens.mean()),
        "p50_len": float(lens.quantile(0.50)),
        "p95_len": float(lens.quantile(0.95)),
        "clicked_in_slate_share": float(np.mean(contains_clicked)) if contains_clicked else 0.0,
    }


def run_eda(cfg: dict) -> dict:
    train = load_train(cfg["paths"]["train"])
    items = load_items(cfg["paths"]["items"])
    test_users = load_test_users(cfg["paths"]["test_users"])

    report = {
        "train_rows": int(len(train)),
        "train_users": int(train["user_id"].nunique()),
        "train_items": int(train["item_id"].nunique()),
        "timestamp_min": str(train["timestamp"].min()),
        "timestamp_max": str(train["timestamp"].max()),
        "purchase_share": float(train["is_purchased"].mean()),
        "rating_positive_share": float((train["rating"] > 0).mean()),
        "duplicate_user_item_rows": int(train.duplicated(["user_id", "item_id"]).sum()),
        "interactions_per_user": {
            "mean": float(train.groupby("user_id").size().mean()),
            "p50": float(train.groupby("user_id").size().quantile(0.50)),
            "p95": float(train.groupby("user_id").size().quantile(0.95)),
        },
        "interactions_per_item": {
            "mean": float(train.groupby("item_id").size().mean()),
            "p50": float(train.groupby("item_id").size().quantile(0.50)),
            "p95": float(train.groupby("item_id").size().quantile(0.95)),
        },
        "impressions": impression_summary(train),
        "items_rows": int(len(items)),
        "items_in_train_share": float(items["item_id"].isin(train["item_id"].unique()).mean()),
        "test_users": int(len(test_users)),
        "test_users_in_train_share": float(test_users["user_id"].isin(train["user_id"].unique()).mean()),
    }
    for col in LIST_COLUMNS:
        if col in items.columns:
            lengths = items[col].map(list_len)
            report[f"{col}_len"] = {
                "missing_or_empty_share": float((lengths == 0).mean()),
                "mean": float(lengths.mean()),
                "p50": float(lengths.quantile(0.50)),
                "p95": float(lengths.quantile(0.95)),
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    artifacts = ensure_dir(Path(cfg["paths"]["artifacts_dir"]))
    report = run_eda(cfg)
    save_json(report, artifacts / "eda_report.json")
    print(report)


if __name__ == "__main__":
    main()

