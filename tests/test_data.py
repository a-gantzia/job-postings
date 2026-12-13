import pandas as pd
import pytest

from techsight.data import annual_salary, load_postings, parse_list, salary_by_state, state_of


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$93708 /yr (est.)", 93_708),
        ("$3760 /mo (est.)", 3_760 * 12),
        ("$37.50 /hr (est.)", 37.5 * 2080),
        ("$135,000 /yr", 135_000),
        ("Not listed", None),
        (None, None),
    ],
)
def test_annual_salary(raw, expected):
    assert annual_salary(raw) == expected


def test_parse_list_is_literal_only():
    assert parse_list("['python', 'sql']") == ["python", "sql"]
    assert parse_list("__import__('os').getcwd()") == []
    assert parse_list(float("nan")) == []


@pytest.mark.parametrize(
    ("location", "state"),
    [("New York, NY", "NY"), ("Remote", "Remote"), ("United States", "Other")],
)
def test_state_of(location, state):
    assert state_of(location) == state


def test_load_postings_has_annual_salary_for_every_row():
    df = load_postings()
    assert len(df) == 767
    assert df["annual_salary"].notna().all()
    assert df["annual_salary"].min() > 20_000
    assert isinstance(df.loc[0, "skills"], list)


def test_salary_by_state():
    df = pd.DataFrame(
        {"state": ["NY", "NY", "Remote", "Other"], "annual_salary": [100.0, 200.0, 150.0, 1.0]}
    )
    out = salary_by_state(df).set_index("state")
    assert "Other" not in out.index
    assert out.loc["NY", "median_salary"] == 150
    assert out.loc["NY", "observations"] == 2
    assert pd.isna(out.loc["Remote", "median_salary_after_COL"])
