"""Salary model: features from a posting, cross-validated model choice, and prediction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from techsight.data import COMPANY_REVENUES, COMPANY_SIZES, SENIORITY_LEVELS

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "salary_model.joblib"

# Real languages only: the upstream keyword extractor also tagged words such as
# "reason", "org" and "v" as languages.
LANGUAGES = [
    "python", "sql", "r", "java", "c", "scala", "sas", "matlab",
    "go", "javascript", "c++", "c#", "shell", "julia", "vba",
]  # fmt: skip
CATEGORICAL = ["job_category", "state", "company_type", "company_sector"]
MIN_SKILL_COUNT = 100
SEED = 42


def _ordinal(value: object, levels: list[str]) -> float:
    return float(levels.index(value)) if value in levels else np.nan


@dataclass
class FeatureBuilder:
    """Turns postings (or one user's answers) into a numeric frame with a fixed column set."""

    skills: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=lambda: list(LANGUAGES))

    @classmethod
    def fit(cls, postings: pd.DataFrame, min_skill_count: int = MIN_SKILL_COUNT) -> FeatureBuilder:
        counts = Counter(s for row in postings["skills"] for s in row)
        skills = sorted(s for s, n in counts.items() if n >= min_skill_count)
        return cls(skills=skills)

    def transform(self, postings: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=postings.index)
        out["seniority"] = postings["seniority"].map(lambda v: _ordinal(v, SENIORITY_LEVELS))
        out["company_size"] = postings["company_size"].map(lambda v: _ordinal(v, COMPANY_SIZES))
        out["company_revenue"] = postings["company_revenue"].map(
            lambda v: _ordinal(v, COMPANY_REVENUES)
        )
        for col in CATEGORICAL:
            out[col] = postings[col].fillna("Unknown").astype(str)
        langs = postings["programming_languages"].map(set)
        skills = postings["skills"].map(set)
        for lang in self.languages:
            out[f"lang_{lang}"] = langs.map(lambda s, lang=lang: int(lang in s))
        for skill in self.skills:
            out[f"skill_{skill}"] = skills.map(lambda s, skill=skill: int(skill in s))
        out["n_languages"] = langs.map(len)
        out["n_skills"] = skills.map(len)
        return out


def _encoder() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10),
                CATEGORICAL,
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def candidate_models() -> dict[str, BaseEstimator]:
    """The baseline and the models compared by cross-validation (all predict log salary)."""

    def with_imputation(model: BaseEstimator) -> Pipeline:
        from sklearn.impute import SimpleImputer

        return Pipeline(
            [("encode", _encoder()), ("impute", SimpleImputer(strategy="median")), ("model", model)]
        )

    return {
        "median_baseline": Pipeline([("encode", _encoder()), ("model", DummyRegressor())]),
        "ridge": with_imputation(RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "gradient_boosting": Pipeline(
            [
                ("encode", _encoder()),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        learning_rate=0.05,
                        max_leaf_nodes=15,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    within = np.abs(err) / y_true <= 0.2
    return {
        "mae": float(np.mean(np.abs(err))),
        "median_abs_error": float(np.median(np.abs(err))),
        "r2": float(1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2)),
        "within_20pct": float(np.mean(within)),
    }


def evaluate(
    postings: pd.DataFrame, n_splits: int = 5, seed: int = SEED
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """Out-of-fold scores in dollars for every candidate, and the out-of-fold predictions.

    The skill vocabulary is learned from all rows; it only uses skill counts, not salaries.
    """
    builder = FeatureBuilder.fit(postings)
    X = builder.transform(postings)
    y = postings["annual_salary"].to_numpy()
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results, oof = {}, {}
    for name, model in candidate_models().items():
        pred = np.exp(cross_val_predict(model, X, np.log(y), cv=folds))
        oof[name] = pred
        results[name] = _scores(y, pred)
    return results, oof


@dataclass
class SalaryModel:
    """A fitted model, its feature builder, and the error band from cross-validation."""

    name: str
    pipeline: BaseEstimator
    features: FeatureBuilder
    band: tuple[float, float]  # multiplicative 10th and 90th percentile of out-of-fold error
    cv_scores: dict[str, dict[str, float]]
    n_rows: int

    @classmethod
    def train(cls, postings: pd.DataFrame, n_splits: int = 5) -> SalaryModel:
        scores, oof = evaluate(postings, n_splits=n_splits)
        best = min((n for n in scores if n != "median_baseline"), key=lambda n: scores[n]["mae"])
        y = postings["annual_salary"].to_numpy()
        ratio = y / oof[best]
        band = (float(np.quantile(ratio, 0.1)), float(np.quantile(ratio, 0.9)))
        features = FeatureBuilder.fit(postings)
        pipeline = clone(candidate_models()[best]).fit(features.transform(postings), np.log(y))
        return cls(best, pipeline, features, band, scores, len(postings))

    def predict(self, postings: pd.DataFrame) -> np.ndarray:
        return np.exp(self.pipeline.predict(self.features.transform(postings)))

    def estimate(self, answers: dict) -> dict[str, float]:
        """Point estimate and an 80% range for one person's answers (see ``answers_frame``)."""
        point = float(self.predict(answers_frame(answers))[0])
        return {"estimate": point, "low": point * self.band[0], "high": point * self.band[1]}

    def save(self, path: Path | str = MODEL_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path | str = MODEL_PATH) -> SalaryModel:
        return joblib.load(path)


def answers_frame(answers: dict) -> pd.DataFrame:
    """One-row frame in the postings layout from the app's form answers."""
    row = {
        "seniority": answers.get("seniority"),
        "company_size": answers.get("company_size"),
        "company_revenue": answers.get("company_revenue"),
        "job_category": answers.get("job_category"),
        "state": answers.get("state"),
        "company_type": answers.get("company_type"),
        "company_sector": answers.get("company_sector"),
        "programming_languages": list(answers.get("programming_languages", [])),
        "skills": list(answers.get("skills", [])),
    }
    return pd.DataFrame([row])
