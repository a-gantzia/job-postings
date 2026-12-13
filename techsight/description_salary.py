"""Salary band from a free-text job description, via a fine-tuned classifier on Hugging Face.

The model (``benjaminrio/job-salary-classifier``) is hosted on the Hugging Face Inference API;
the caller supplies their own API token, which is sent only to Hugging Face.
"""

from __future__ import annotations

import requests

API_URL = "https://api-inference.huggingface.co/models/benjaminrio/job-salary-classifier"
SALARY_BANDS = [
    "$10,000 to $57,844",
    "$57,844 to $105,675",
    "$105,675 to $153,506",
    "$153,506 to $201,337",
    "$201,337 to $249,168",
    "$249,168 to $297,000",
]


def top_band(scores: list[dict]) -> str:
    """Band of the highest-scoring label (labels look like ``LABEL_3``)."""
    best = max(scores, key=lambda item: item["score"])
    return SALARY_BANDS[int(best["label"].split("_")[1])]


def predict_band(description: str, api_token: str, timeout: float = 30) -> str:
    response = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_token}"},
        json={"inputs": description},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    scores = payload[0] if payload and isinstance(payload[0], list) else payload
    return top_band(scores)
