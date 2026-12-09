"""Обучение LambdaRank и генерация submission.csv."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import build_query_frequency, make_features
from metrics import grouped_ndcg_eval, mean_ndcg_at_10

KEYS = ["search_id", "item_id"]


def ordered_group_data(frame: pd.DataFrame, features: pd.DataFrame, target=None):
    """Сгруппировать строки по search_id; item_id задаёт стабильный порядок внутри группы."""
    order = np.lexsort((
        frame["item_id"].astype(str).to_numpy(),
        frame["search_id"].astype(str).to_numpy(),
    ))
    ordered_frame = frame.iloc[order].reset_index(drop=True)
    ordered_x = features.iloc[order].reset_index(drop=True)
    group_sizes = ordered_frame.groupby("search_id", sort=False).size().to_numpy()
    y = None if target is None else np.asarray(target)[order]
    return ordered_frame, ordered_x, group_sizes, y


def make_lgb_dataset(x, y, groups, categorical, reference=None):
    return lgb.Dataset(
        x,
        label=y,
        group=groups,
        categorical_feature=categorical or "auto",
        reference=reference,
        free_raw_data=False,
    )


def train_model(x_train, y_train, groups_train, x_valid, y_valid, groups_valid,
                valid_item_ids, categorical, iterations, patience=60):
    params = {
        "objective": "lambdarank",
        "metric": "None",
        "label_gain": [0, 1, 2, 3],
        "lambdarank_truncation_level": 15,
        "learning_rate": 0.045,
        "num_leaves": 63,
        "max_depth": -1,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 5.0,
        "verbosity": -1,
        "num_threads": -1,
        "seed": 42,
        "feature_fraction_seed": 42,
        "bagging_seed": 42,
    }
    dtrain = make_lgb_dataset(x_train, y_train, groups_train, categorical)
    dvalid = make_lgb_dataset(x_valid, y_valid, groups_valid, categorical, reference=dtrain)

    callbacks = [
        lgb.early_stopping(stopping_rounds=patience, verbose=True),
        lgb.log_evaluation(period=50),
    ]
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=iterations,
        valid_sets=[dvalid],
        valid_names=["validation"],
        feval=grouped_ndcg_eval(valid_item_ids),
        callbacks=callbacks,
    )
    return model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/train.csv.gz")
    parser.add_argument("--test", type=Path, default=ROOT / "data/test.csv.gz")
    parser.add_argument("--sample-submission", type=Path, default=ROOT / "data/sample_submission.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    parser.add_argument("--model-out", type=Path, default=ROOT / "models/ranker.txt")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--valid-day", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=800)
    parser.add_argument("--quick", action="store_true", help="Smoke-test: меньше строк и итераций")
    return parser.parse_args()


def main():
    args = parse_args()
    for path in (args.train, args.test, args.sample_submission):
        if not path.exists():
            raise FileNotFoundError(f"Не найден файл: {path}")

    print("Читаем данные...")
    usecols = [
        "search_id", "item_id", "day", "pctr", "price", "item_age_days",
        "category", "location_id", "query", "title", "user_known",
        "user_history_present", "user_views_7d", "user_item_views_7d",
        "user_logcat_views_7d", "user_item_hours_since_view",
        "user_logcat_view_share_7d", "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
        "target",
    ]
    dtype = {
        "search_id": "string", "item_id": "string", "day": "int8",
        "pctr": "float32", "price": "float32", "item_age_days": "float32",
        "category": "int32", "location_id": "int32", "query": "string", "title": "string",
        "user_known": "float32", "user_history_present": "float32", "user_views_7d": "float32",
        "user_item_views_7d": "float32", "user_logcat_views_7d": "float32",
        "user_item_hours_since_view": "float32", "user_logcat_view_share_7d": "float32",
        "user_logcat_hours_since_view": "float32", "user_logcat_median_view_price_7d": "float32",
        "price_vs_user_logcat_median_7d": "float32", "target": "int8",
    }
    # В quick-режиме читаем только несколько целых выдач на каждый день, чтобы проверить пайплайн без загрузки всего датасета.
    if args.quick:
        def read_quick(path, is_train):
            chunks = []
            limit = 300 if is_train else 500
            selected_by_day = {}
            selected_test = set()
            for chunk in pd.read_csv(path, compression="infer", usecols=lambda c: c in usecols,
                                     dtype={k: v for k, v in dtype.items() if k != "target" or is_train},
                                     chunksize=150_000):
                if is_train:
                    for day in chunk["day"].drop_duplicates().tolist():
                        selected = selected_by_day.setdefault(int(day), set())
                        if len(selected) < limit:
                            candidates = chunk.loc[chunk["day"].eq(day), "search_id"].drop_duplicates()
                            selected.update(candidates[~candidates.isin(selected)].head(limit-len(selected)).tolist())
                    mask = pd.Series(False, index=chunk.index)
                    for day, ids in selected_by_day.items():
                        if ids:
                            mask |= chunk["day"].eq(day) & chunk["search_id"].isin(ids)
                    chunks.append(chunk.loc[mask].copy())
                    if len(selected_by_day) >= 5 and all(len(selected_by_day.get(day, set())) >= limit for day in range(5)):
                        break
                else:
                    if len(selected_test) < limit:
                        candidates = chunk["search_id"].drop_duplicates()
                        selected_test.update(candidates[~candidates.isin(selected_test)].head(limit-len(selected_test)).tolist())
                    chunks.append(chunk[chunk["search_id"].isin(selected_test)].copy())
                    if len(selected_test) >= limit:
                        # Give a boundary-spanning final search one more chunk if needed.
                        if len(chunks) >= 2:
                            break
            return pd.concat(chunks, ignore_index=True)
        train = read_quick(args.train, True)
        test = read_quick(args.test, False)
    else:
        train = pd.read_csv(args.train, compression="infer", usecols=lambda c: c in usecols, dtype=dtype)
        test = pd.read_csv(args.test, compression="infer", usecols=lambda c: c in usecols and c != "target",
                           dtype={k: v for k, v in dtype.items() if k != "target"})
    sample = pd.read_csv(args.sample_submission, dtype={"search_id": "string", "item_id": "string"})

    required = {"search_id", "item_id", "target"}
    if not required.issubset(train.columns):
        raise ValueError(f"В train отсутствуют колонки: {sorted(required - set(train.columns))}")
    if not set(KEYS).issubset(test.columns):
        raise ValueError("В test должны быть search_id и item_id")
    if train["target"].isna().any() or not set(train["target"].unique()).issubset({0, 1, 3}):
        raise ValueError("Ожидаются target из множества {0, 1, 3}")

    if args.quick:
        args.iterations = min(args.iterations, 30)

    print(f"Train: {train.shape}; test: {test.shape}")
    query_frequency = build_query_frequency(train)

    print("Строим признаки...")
    x_train_all, categorical = make_features(train, query_frequency)
    x_test, _ = make_features(test, query_frequency)
    y_all = train["target"].to_numpy(dtype=np.int32)
    # Удаляем тяжёлые текстовые поля после извлечения признаков.
    for frame in (train, test):
        for col in ("query", "title"):
            if col in frame.columns:
                frame.drop(columns=col, inplace=True)

    if "day" in train.columns and train["day"].nunique() > 1:
        valid_mask = train["day"].eq(args.valid_day).to_numpy()
        if not valid_mask.any() or (~valid_mask).sum() == 0:
            raise ValueError(f"Не удалось разделить train по day={args.valid_day}; проверьте --valid-day.")
        fit_mask = ~valid_mask
    else:
        raise ValueError("Для временной валидации в train требуется колонка day с несколькими значениями.")

    fit_frame, fit_x, fit_groups, fit_y = ordered_group_data(
        train.loc[fit_mask], x_train_all.loc[fit_mask], y_all[fit_mask]
    )
    valid_frame, valid_x, valid_groups, valid_y = ordered_group_data(
        train.loc[valid_mask], x_train_all.loc[valid_mask], y_all[valid_mask]
    )

    print("Обучаем валидационную модель...")
    valid_model = train_model(
        fit_x, fit_y, fit_groups,
        valid_x, valid_y, valid_groups,
        valid_frame["item_id"].to_numpy(),
        categorical,
        args.iterations,
    )
    valid_pred = valid_model.predict(valid_x, num_iteration=valid_model.best_iteration)
    valid_result = valid_frame[KEYS].copy()
    valid_result["target"] = valid_y
    valid_result["score"] = valid_pred
    validation_score = mean_ndcg_at_10(valid_result)
    best_iteration = int(valid_model.best_iteration or args.iterations)
    print(f"Validation NDCG@10 (positive searches only): {validation_score:.8f}")
    print(f"Best iteration: {best_iteration}")

    # Переобучаемся на всём train с числом итераций, выбранным на временной валидации.
    full_frame, full_x, full_groups, full_y = ordered_group_data(train, x_train_all, y_all)
    dtrain_full = make_lgb_dataset(full_x, full_y, full_groups, categorical)
    params = valid_model.params.copy()
    params.pop("num_iterations", None)
    final_model = lgb.train(params, dtrain_full, num_boost_round=best_iteration)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(args.model_out))

    print("Строим test-прогноз...")
    scores = final_model.predict(x_test)
    submission = test[KEYS].copy()
    submission["score"] = scores.astype(float)
    sample_check = sample
    if args.quick:
        sample_check = sample[sample["search_id"].isin(test["search_id"].unique())].copy()
    if len(submission) != len(sample_check):
        raise ValueError("Размер test не совпадает с соответствующей частью sample_submission.")
    # Проверяем не только длину, но и точное множество ключей шаблона.
    check = sample_check[KEYS].merge(submission[KEYS], on=KEYS, how="outer", indicator=True)
    if not check["_merge"].eq("both").all():
        raise ValueError("Пары search_id,item_id в test и sample_submission различаются.")
    if not np.isfinite(submission["score"]).all():
        raise ValueError("Модель выдала не конечные score.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)

    importance = pd.DataFrame({
        "feature": final_model.feature_name(),
        "importance_gain": final_model.feature_importance(importance_type="gain"),
        "importance_split": final_model.feature_importance(importance_type="split"),
    }).sort_values("importance_gain", ascending=False)
    importance.to_csv(args.reports_dir / "feature_importance.csv", index=False)

    report = {
        "validation_metric": "mean NDCG@10 over searches with target > 0",
        "validation_day": args.valid_day,
        "validation_ndcg_at_10": validation_score,
        "best_iteration": best_iteration,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_searches": int(train["search_id"].nunique()),
        "test_searches": int(test["search_id"].nunique()),
        "features": list(full_x.columns),
    }
    with (args.reports_dir / "validation.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Готово: {args.output}")
    print(f"Модель: {args.model_out}")
    print(f"Отчёт: {args.reports_dir / 'validation.json'}")
    print("Теперь упакуйте submission командой из README.")


if __name__ == "__main__":
    main()
