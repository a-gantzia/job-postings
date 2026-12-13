"""Load the cleaned job postings and normalise the fields the models and charts use."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POSTINGS_CSV = DATA_DIR / "clean_job_postings_w_salary.csv"
SALARY_COL_CSV = DATA_DIR / "salary_cost_of_living.csv"

HOURS_PER_YEAR = 2080
_PERIOD_TO_ANNUAL = {"yr": 1, "mo": 12, "hr": HOURS_PER_YEAR}
_ESTIMATE_RE = re.compile(r"\$\s*([\d,.]+)\s*/\s*(yr|mo|hr)")
_STATE_RE = re.compile(r",\s*([A-Z]{2})$")

SENIORITY_LEVELS = ["junior", "mid", "senior"]
COMPANY_SIZES = [
    "1 to 50 Employees",
    "51 to 200 Employees",
    "201 to 500 Employees",
    "501 to 1000 Employees",
    "1001 to 5000 Employees",
    "5001 to 10000 Employees",
    "10000+ Employees",
]
COMPANY_REVENUES = [
    "Less than $1 million (USD)",
    "$1 to $5 million (USD)",
    "$5 to $25 million (USD)",
    "$25 to $100 million (USD)",
    "$100 to $500 million (USD)",
    "$500 million to $1 billion (USD)",
    "$1 to $5 billion (USD)",
    "$5 to $10 billion (USD)",
    "$10+ billion (USD)",
]


def parse_list(value: object) -> list[str]:
    """Parse a list stored as text (``"['python', 'sql']"``) without ``eval``."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return [str(v) for v in parsed] if isinstance(parsed, (list, tuple)) else []


def annual_salary(estimate: object) -> float | None:
    """Turn a Glassdoor estimate such as ``"$7000 /mo (est.)"`` into dollars per year."""
    if not isinstance(estimate, str):
        return None
    match = _ESTIMATE_RE.search(estimate)
    if not match:
        return None
    amount = float(match.group(1).replace(",", ""))
    return amount * _PERIOD_TO_ANNUAL[match.group(2)]


def state_of(location: object) -> str:
    """Two-letter state for ``"Seattle, WA"``, ``"Remote"`` for remote roles, else ``"Other"``."""
    if not isinstance(location, str):
        return "Other"
    if location.strip().lower() == "remote":
        return "Remote"
    match = _STATE_RE.search(location.strip())
    return match.group(1) if match else "Other"


def load_postings(path: Path | str = POSTINGS_CSV) -> pd.DataFrame:
    """Cleaned postings with parsed list columns, an annual salary and a state column."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["programming_languages"] = df["programming_languages"].map(parse_list)
    df["skills"] = df["skills"].map(parse_list)
    df["annual_salary"] = df["salary estimate"].map(annual_salary)
    df["state"] = df["location"].map(state_of)
    return df


def salary_by_state(postings: pd.DataFrame, cost_path: Path | str = SALARY_COL_CSV) -> pd.DataFrame:
    """Average and median annual salary per state, with salary left after living costs.

    Living costs come from the per-state ``median_total_cost`` column of the cost-of-living
    table (the same for every role). Remote postings get no living-cost figure.
    """
    stats = (
        postings.groupby("state")["annual_salary"]
        .agg(average_salary="mean", median_salary="median", observations="size")
        .reset_index()
    )
    costs = pd.read_csv(cost_path).groupby("state", as_index=False)["median_total_cost"].first()
    out = stats[stats["state"] != "Other"].merge(costs, on="state", how="left")
    out["median_salary_after_COL"] = out["median_salary"] - out["median_total_cost"]
    out["hovertext"] = (
        out["state"]
        + "<br>Average salary: $"
        + out["average_salary"].round(-2).map("{:,.0f}".format)
        + "<br>Postings: "
        + out["observations"].astype(str)
    )
    return out
