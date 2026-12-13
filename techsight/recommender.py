"""Content-based job recommender: TF-IDF over each posting's skills, languages and location."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

RESULT_COLUMNS = {
    "clean_job_title": "Job title",
    "location": "Location",
    "salary estimate": "Salary estimate",
    "rating": "Company rating",
}


def _profile(languages: list[str], skills: list[str], location: str) -> str:
    return " ".join([*languages, *skills, str(location).lower()])


class JobRecommender:
    def __init__(self, postings: pd.DataFrame) -> None:
        self.postings = postings.reset_index(drop=True)
        docs = [
            _profile(langs, skills, loc)
            for langs, skills, loc in zip(
                self.postings["programming_languages"],
                self.postings["skills"],
                self.postings["location"],
                strict=True,
            )
        ]
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(docs)

    def recommend(self, skills: list[str], areas: list[str], k: int = 5) -> pd.DataFrame:
        """Top ``k`` postings most similar to the given skills and preferred areas."""
        query = " ".join(s.strip().lower() for s in [*skills, *areas] if s and s.strip())
        if not query:
            return self.postings.head(0)[list(RESULT_COLUMNS)].rename(columns=RESULT_COLUMNS)
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        top = scores.argsort()[::-1][:k]
        return self.postings.iloc[top][list(RESULT_COLUMNS)].rename(columns=RESULT_COLUMNS)
