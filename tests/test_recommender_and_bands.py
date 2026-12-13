import pytest

from techsight.data import load_postings
from techsight.description_salary import top_band
from techsight.recommender import JobRecommender


@pytest.fixture(scope="module")
def recommender() -> JobRecommender:
    return JobRecommender(load_postings())


def test_recommend_returns_k_rows(recommender):
    out = recommender.recommend(["python", "sql"], ["remote"], k=3)
    assert len(out) == 3
    assert list(out.columns) == ["Job title", "Location", "Salary estimate", "Company rating"]


def test_recommend_prefers_requested_location(recommender):
    out = recommender.recommend(["python"], ["new york"], k=5)
    assert out["Location"].str.contains("New York").any()


def test_empty_query_returns_empty_frame(recommender):
    assert recommender.recommend([], [" "]).empty


def test_top_band_uses_highest_score_not_highest_label():
    scores = [{"label": "LABEL_5", "score": 0.1}, {"label": "LABEL_1", "score": 0.7}]
    assert top_band(scores) == top_band([scores[1]])
    assert top_band(scores) != top_band([scores[0]])
