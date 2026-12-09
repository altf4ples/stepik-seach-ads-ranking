"""Метрики ранжирования, соответствующие условию Stepik."""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["search_id", "item_id"]
K = 10
DISCOUNTS = 1.0 / np.log2(np.arange(2, K + 2))


def ndcg_at_10_by_search(
    frame: pd.DataFrame,
    score_col: str = "score",
    target_col: str = "target",
) -> pd.DataFrame:
    """Вернуть NDCG@10 для каждой выдачи с хотя бы одним target > 0.

    Tie-break воспроизводит условие задания: при одинаковом score
    лексикографически меньший item_id идёт выше.
    """
    required = {"search_id", "item_id", score_col, target_col}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    rows = []
    for search_id, group in frame.groupby("search_id", sort=False):
        y = group[target_col].to_numpy(dtype=float)
        if not np.any(y > 0):
            continue

        ordered = group.sort_values(
            [score_col, "item_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        gains = ordered[target_col].to_numpy(dtype=float)[:K]
        discounts = DISCOUNTS[: len(gains)]
        dcg = float(np.sum(gains * discounts))

        ideal = np.sort(y)[::-1][:K]
        idcg = float(np.sum(ideal * DISCOUNTS[: len(ideal)]))
        rows.append((search_id, dcg / idcg if idcg > 0 else 0.0))

    return pd.DataFrame(rows, columns=["search_id", "ndcg@10"])


def mean_ndcg_at_10(frame: pd.DataFrame, **kwargs) -> float:
    values = ndcg_at_10_by_search(frame, **kwargs)["ndcg@10"]
    return float(values.mean()) if len(values) else 0.0


def grouped_ndcg_eval(item_ids: np.ndarray):
    """Фабрика feval для LightGBM; item_ids должны соответствовать порядку Dataset."""
    item_ids = np.asarray(item_ids).astype(str)

    def evaluate(predictions, dataset):
        labels = dataset.get_label()
        group_sizes = dataset.get_group()
        offset = 0
        values = []
        for size in group_sizes:
            end = offset + int(size)
            y = labels[offset:end]
            if np.any(y > 0):
                local_order = np.lexsort((item_ids[offset:end], -predictions[offset:end]))
                ranked_y = y[local_order][:K]
                ideal_y = np.sort(y)[::-1][:K]
                dcg = np.sum(ranked_y * DISCOUNTS[: len(ranked_y)])
                idcg = np.sum(ideal_y * DISCOUNTS[: len(ideal_y)])
                values.append(float(dcg / idcg) if idcg else 0.0)
            offset = end
        return "ndcg10_positive_only", float(np.mean(values)) if values else 0.0, True

    return evaluate
