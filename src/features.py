"""Feature engineering для поискового ранжирования."""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_CANDIDATES = [
    "day", "pctr", "price", "item_age_days",
    "user_known", "user_history_present", "user_views_7d",
    "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def build_query_frequency(train: pd.DataFrame) -> dict:
    """Частота запроса считается только по обучающей выборке."""
    if "query" not in train:
        return {}
    return train["query"].fillna("").astype(str).value_counts().to_dict()


def make_features(frame: pd.DataFrame, query_frequency: dict) -> tuple[pd.DataFrame, list[str]]:
    """Преобразовать исходный датафрейм в матрицу числовых и категориальных признаков."""
    x = pd.DataFrame(index=frame.index)

    for col in NUMERIC_CANDIDATES:
        if col in frame.columns:
            x[col] = pd.to_numeric(frame[col], errors="coerce").astype("float32")

    if "price" in x:
        x["price_log1p"] = np.log1p(x["price"].clip(lower=0)).astype("float32")
    if "item_age_days" in x:
        x["item_age_log1p"] = np.log1p(x["item_age_days"].clip(lower=0)).astype("float32")
    if "pctr" in x:
        p = x["pctr"].clip(1e-6, 1 - 1e-6)
        x["pctr_logit"] = np.log(p / (1 - p)).astype("float32")

    categorical = []
    for col in ("category", "location_id"):
        if col in frame.columns:
            # В исходных данных это обезличенные коды, а не непрерывные величины.
            x[col] = pd.to_numeric(frame[col], errors="coerce").fillna(-1).astype("int32")
            categorical.append(col)

    if "query" in frame.columns:
        query = frame["query"].fillna("").astype(str)
        x["query_frequency"] = query.map(query_frequency).fillna(0).astype("float32")
        x["query_frequency_log1p"] = np.log1p(x["query_frequency"]).astype("float32")
        x["query_char_len"] = query.str.len().astype("float32")
        x["query_word_count"] = query.str.count(r"\w+").astype("float32")

    if "title" in frame.columns:
        title = frame["title"].fillna("").astype(str)
        x["title_char_len"] = title.str.len().astype("float32")
        x["title_word_count"] = title.str.count(r"\w+").astype("float32")
        x["title_digit_count"] = title.str.count(r"\d").astype("float32")
        x["title_has_hidden_marker"] = title.str.contains(r"\[скрыто\]", regex=True).astype("int8")

    # Позиция и относительные значения объявления внутри конкретной выдачи.
    if "search_id" in frame.columns:
        grouped = frame.groupby("search_id", sort=False, observed=True)
        if "pctr" in frame.columns:
            x["pctr_rank_pct"] = grouped["pctr"].rank(method="average", pct=True).astype("float32")
        if "price" in frame.columns:
            price = pd.to_numeric(frame["price"], errors="coerce")
            median_price = price.groupby(frame["search_id"], sort=False).transform("median")
            x["price_vs_search_median"] = (
                np.log1p(price.clip(lower=0)) - np.log1p(median_price.clip(lower=0))
            ).astype("float32")
            x["price_rank_pct"] = grouped["price"].rank(method="average", pct=True).astype("float32")
        if "item_age_days" in frame.columns:
            x["age_rank_pct"] = grouped["item_age_days"].rank(method="average", pct=True).astype("float32")

    x.replace([np.inf, -np.inf], np.nan, inplace=True)
    return x, categorical
