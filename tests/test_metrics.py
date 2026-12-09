import pandas as pd
import pytest

from src.metrics import mean_ndcg_at_10, ndcg_at_10_by_search


def test_perfect_ranking_has_ndcg_one():
    df = pd.DataFrame({
        "search_id": ["a", "a", "a"],
        "item_id": ["1", "2", "3"],
        "target": [3, 1, 0],
        "score": [0.9, 0.5, 0.1],
    })
    assert mean_ndcg_at_10(df) == pytest.approx(1.0)


def test_tie_break_uses_lexicographically_smaller_item_id():
    df = pd.DataFrame({
        "search_id": ["a", "a"],
        "item_id": ["b", "a"],
        "target": [0, 3],
        "score": [0.5, 0.5],
    })
    assert mean_ndcg_at_10(df) == pytest.approx(1.0)


def test_zero_positive_searches_are_excluded():
    df = pd.DataFrame({
        "search_id": ["a", "b", "b"],
        "item_id": ["1", "2", "3"],
        "target": [0, 3, 0],
        "score": [1.0, 1.0, 0.0],
    })
    result = ndcg_at_10_by_search(df)
    assert result["search_id"].tolist() == ["b"]
    assert result["ndcg@10"].iloc[0] == pytest.approx(1.0)


def test_empty_positive_set_returns_zero():
    df = pd.DataFrame({
        "search_id": ["a"],
        "item_id": ["1"],
        "target": [0],
        "score": [0.1],
    })
    assert mean_ndcg_at_10(df) == 0.0
