import pandas as pd
import pytest

from techsight.data import load_postings
from techsight.salary_model import FeatureBuilder, SalaryModel, answers_frame


@pytest.fixture(scope="module")
def postings() -> pd.DataFrame:
    return load_postings()


@pytest.fixture(scope="module")
def model(postings) -> SalaryModel:
    return SalaryModel.train(postings, n_splits=3)


def test_language_flags_match_whole_items_not_substrings():
    frame = answers_frame({"programming_languages": ["sql"], "skills": []})
    features = FeatureBuilder().transform(frame)
    assert features.loc[0, "lang_sql"] == 1
    assert features.loc[0, "lang_r"] == 0  # "r" is not a substring match for "sql"


def test_features_have_fixed_columns(postings):
    builder = FeatureBuilder.fit(postings)
    full = builder.transform(postings)
    one = builder.transform(answers_frame({"skills": ["nonexistent skill"]}))
    assert list(full.columns) == list(one.columns)


def test_model_beats_median_baseline(model):
    scores = model.cv_scores
    assert model.name != "median_baseline"
    assert scores[model.name]["mae"] < scores["median_baseline"]["mae"]


def test_estimate_returns_ordered_range(model):
    result = model.estimate(
        {
            "job_category": "data scientist",
            "seniority": "senior",
            "state": "CA",
            "programming_languages": ["python", "sql"],
            "skills": [],
            "company_type": "Company - Public",
            "company_sector": "Information Technology",
            "company_size": "10000+ Employees",
            "company_revenue": "$10+ billion (USD)",
        }
    )
    assert result["low"] < result["estimate"] < result["high"]
    assert 30_000 < result["estimate"] < 400_000


def test_save_and_load_round_trip(model, postings, tmp_path):
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = SalaryModel.load(path)
    sample = postings.head(5)
    assert (loaded.predict(sample) == model.predict(sample)).all()
